"""FastAPI server – REST endpoints, SSE streaming, and WebSocket for approval mode."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.api.export import export_pdf, markdown_to_html
from src.api.runner import OfflineDemoRunner, ResearchEvent, ResearchRunner
from src.config import get_settings

logger = logging.getLogger(__name__)

APP_VERSION = "0.2.0"

# --- App Setup ---

app = FastAPI(
    title="Multi-Agent Research Assistant",
    description="A multi-agent system that produces comprehensive, cited research reports.",
    version=APP_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().parsed_cors_origins,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["*"],
)

# --- State ---

# Active research sessions: session_id -> {user_id, topic, status, report, events}
sessions: dict[str, dict[str, Any]] = {}

# Per-session asyncio.Condition for event-driven SSE notifications
session_conditions: dict[str, asyncio.Condition] = {}

# WebSocket connections for approval mode: session_id -> WebSocket
approval_connections: dict[str, WebSocket] = {}

# Background tasks for research: session_id -> asyncio.Task[None]
session_tasks: dict[str, asyncio.Task[None]] = {}

# Runner instance (lazy init)
_runner: ResearchRunner | OfflineDemoRunner | None = None


def get_runner() -> ResearchRunner | OfflineDemoRunner:
    """Get or create the ResearchRunner (or OfflineDemoRunner) singleton."""
    global _runner
    if _runner is None:
        settings = get_settings()
        if settings.offline_demo:
            logger.info("Initializing OfflineDemoRunner (OFFLINE_DEMO=true)")
            _runner = OfflineDemoRunner()
        else:
            _runner = ResearchRunner()
    return _runner


def reset_server_state() -> None:
    """Reset in-memory server state and runner singleton (for tests)."""
    global _runner
    sessions.clear()
    session_conditions.clear()
    approval_connections.clear()
    session_tasks.clear()
    _runner = None


def _can_accept_approval(session_id: str) -> bool:
    """Return True only when session is active in approval mode."""
    session = sessions.get(session_id)
    if session is None:
        return False
    return session.get("mode") == "approval" and session.get("status") not in ("complete", "error")


async def _evict_old_sessions() -> None:
    """Evict oldest completed/errored sessions when exceeding max_sessions."""
    max_sessions = max(1, get_settings().max_sessions)
    if len(sessions) < max_sessions:
        return

    terminal_ids = [
        sid for sid, data in sessions.items() if data.get("status") in ("complete", "error")
    ]
    for sid in terminal_ids:
        if len(sessions) < max_sessions:
            break
        sessions.pop(sid, None)
        cond = session_conditions.pop(sid, None)
        if cond is not None:
            async with cond:
                cond.notify_all()
        approval_connections.pop(sid, None)
        if _runner is not None:
            _runner.cleanup_session(sid)


async def _append_event(session_id: str, event: ResearchEvent) -> None:
    """Append an event to a session and notify SSE subscribers immediately."""
    session = sessions.get(session_id)
    if session is None:
        return
    session["events"].append(event)
    cond = session_conditions.get(session_id)
    if cond is not None:
        async with cond:
            cond.notify_all()


# --- Request/Response Models ---


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["auto", "approval"] = "auto"

    @field_validator("topic")
    @classmethod
    def _validate_topic(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Research topic cannot be empty or whitespace.")
        return cleaned


class ResearchResponse(BaseModel):
    session_id: str
    status: str
    topic: str


class SessionStatus(BaseModel):
    session_id: str
    status: str
    topic: str
    report: str | None = None
    event_count: int = 0


class HealthResponse(BaseModel):
    status: str
    version: str
    mode: str
    search_provider: str
    active_sessions: int


# --- Helper ---


def _event_to_sse(event: ResearchEvent) -> str:
    """Convert a ResearchEvent to an SSE-formatted string."""
    data = {
        "type": event.event_type,
        "agent": event.agent,
        "stage": event.stage,
        "status": event.status,
        "content": event.content,
        "timestamp": event.timestamp or datetime.now(timezone.utc).isoformat(),
        "data": event.data,
    }
    return f"data: {json.dumps(data, allow_nan=False)}\n\n"


def _slugify_topic(topic: str) -> str:
    """Sanitize the topic to create a safe ASCII filename slug."""
    cleaned = re.sub(r"[^a-z0-9\s-]", "", topic.lower())
    slug = re.sub(r"[-\s]+", "_", cleaned)
    slug = slug.strip("_")
    return slug[:80] or "research_report"


# --- Endpoints ---


@app.get("/api/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Return service health and configuration metadata."""
    settings = get_settings()
    return HealthResponse(
        status="ok",
        version=APP_VERSION,
        mode="demo" if settings.offline_demo else "live",
        search_provider=settings.search_provider,
        active_sessions=len(sessions),
    )


@app.post("/api/research", response_model=ResearchResponse)
async def start_research(request: ResearchRequest) -> ResearchResponse:
    """Start a new research session."""
    await _evict_old_sessions()

    session_id = f"session_{uuid.uuid4().hex[:12]}"
    user_id = f"user_{uuid.uuid4().hex[:8]}"

    sessions[session_id] = {
        "user_id": user_id,
        "topic": request.topic,
        "mode": request.mode,
        "status": "started",
        "report": None,
        "events": [],
    }
    session_conditions[session_id] = asyncio.Condition()

    # Launch the pipeline in the background and track the task
    task = asyncio.create_task(_run_pipeline(session_id, user_id, request.topic, request.mode))
    session_tasks[session_id] = task

    return ResearchResponse(
        session_id=session_id,
        status="started",
        topic=request.topic,
    )


async def _run_pipeline(session_id: str, user_id: str, topic: str, mode: str = "auto") -> None:
    """Background task: run the research pipeline and store events."""
    runner = get_runner()

    try:
        async for event in runner.run_research(
            topic=topic,
            user_id=user_id,
            session_id=session_id,
            mode=mode,
        ):
            event.timestamp = datetime.now(timezone.utc).isoformat()

            if session_id in sessions:
                if event.event_type == "pipeline_status":
                    if event.status == "complete":
                        sessions[session_id]["status"] = "complete"
                        sessions[session_id]["report"] = event.data.get("report", "")
                    elif event.status == "error":
                        sessions[session_id]["status"] = "error"
                await _append_event(session_id, event)

    except asyncio.CancelledError:
        logger.info("Pipeline cancelled for %s", session_id)
        if session_id in sessions:
            sessions[session_id]["status"] = "error"
            await _append_event(
                session_id,
                ResearchEvent(
                    event_type="pipeline_status",
                    status="error",
                    content="Research cancelled by user.",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                ),
            )
        raise
    except Exception as e:
        logger.error("Pipeline failed for %s: %s", session_id, e, exc_info=True)
        if session_id in sessions:
            sessions[session_id]["status"] = "error"
            await _append_event(
                session_id,
                ResearchEvent(
                    event_type="pipeline_status",
                    status="error",
                    content=str(e),
                    timestamp=datetime.now(timezone.utc).isoformat(),
                ),
            )
    finally:
        session_tasks.pop(session_id, None)
        if _runner is not None:
            _runner.cleanup_session(session_id)


@app.get("/api/research/{session_id}", response_model=SessionStatus)
async def get_research_status(session_id: str) -> SessionStatus:
    """Get the status of a research session."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[session_id]
    return SessionStatus(
        session_id=session_id,
        status=session["status"],
        topic=session["topic"],
        report=session.get("report"),
        event_count=len(session["events"]),
    )


@app.get("/api/research/{session_id}/stream")
async def stream_research(session_id: str) -> StreamingResponse:
    """SSE endpoint for real-time research progress (event-driven)."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    async def event_generator():
        """Yield SSE events immediately as they arrive."""
        last_index = 0
        cond = session_conditions.setdefault(session_id, asyncio.Condition())

        while True:
            session = sessions.get(session_id)
            if session is None:
                break

            events = session["events"]

            while last_index < len(events):
                event = events[last_index]
                yield _event_to_sse(event)
                last_index += 1

                if event.event_type == "pipeline_status" and event.status in (
                    "complete",
                    "error",
                ):
                    return

            timed_out = False
            async with cond:
                if session_id in sessions and last_index >= len(sessions[session_id]["events"]):
                    try:
                        await asyncio.wait_for(cond.wait(), timeout=15.0)
                    except asyncio.TimeoutError:
                        timed_out = True
            if timed_out:
                # Send SSE keep-alive comment outside lock to prevent blocking producers
                yield ": keep-alive\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/research/{session_id}/report")
async def get_report(session_id: str) -> Response:
    """Download the research report as Markdown."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[session_id]
    report = session.get("report")
    topic = session.get("topic", "report")

    if not report:
        raise HTTPException(status_code=404, detail="Report not available yet")

    filename = f"report_{_slugify_topic(topic)}.md"
    return Response(
        content=report,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/research/{session_id}/report/pdf")
async def get_report_pdf(session_id: str) -> Response:
    """Download the research report as PDF."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[session_id]
    report = session.get("report")
    topic = session.get("topic", "report")

    if not report:
        raise HTTPException(status_code=404, detail="Report not available yet")

    try:
        pdf_bytes = await asyncio.to_thread(export_pdf, report)
        filename = f"report_{_slugify_topic(topic)}.pdf"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/api/research/{session_id}/report/html")
async def get_report_html(session_id: str) -> Response:
    """Download the research report as HTML."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session = sessions[session_id]
    report = session.get("report")
    topic = session.get("topic", "report")

    if not report:
        raise HTTPException(status_code=404, detail="Report not available yet")

    html_content = markdown_to_html(report)
    filename = f"report_{_slugify_topic(topic)}.html"
    return Response(
        content=html_content,
        media_type="text/html",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# --- Approval & Cancellation Endpoints ---


class ApprovalRequest(BaseModel):
    approved: bool


@app.patch("/api/research/{session_id}")
async def patch_approval(session_id: str, request: ApprovalRequest) -> dict[str, str]:
    """Approve or reject a pending research plan via HTTP PATCH."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    decision = "approved" if request.approved else "rejected"
    sessions[session_id]["approval_status"] = decision

    if _can_accept_approval(session_id):
        get_runner().resolve_approval(session_id, decision)

    ws = approval_connections.get(session_id)
    if ws:
        try:
            await ws.send_json({"type": "approval_ack", "status": decision})
        except Exception:
            pass

    return {"status": decision}


@app.post("/api/research/{session_id}/cancel")
async def cancel_research(session_id: str) -> dict[str, str]:
    """Cancel a running research session."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    task = session_tasks.get(session_id)
    if task:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    if _can_accept_approval(session_id):
        get_runner().resolve_approval(session_id, "rejected")

    if session_id in sessions:
        sessions[session_id]["status"] = "error"
        has_final = any(
            e.event_type == "pipeline_status" and e.status in ("complete", "error")
            for e in sessions[session_id]["events"]
        )
        if not has_final:
            await _append_event(
                session_id,
                ResearchEvent(
                    event_type="pipeline_status",
                    status="error",
                    content="Research cancelled by user.",
                    timestamp=datetime.now(timezone.utc).isoformat(),
                ),
            )

    return {"status": "cancelled"}


# --- WebSocket for Approval Mode ---


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str) -> None:
    """WebSocket for approval mode – bidirectional communication."""
    if session_id not in sessions:
        await websocket.close(code=1008)
        return

    origin = websocket.headers.get("origin")
    settings = get_settings()
    allowed_origins = {
        f"http://localhost:{settings.port}",
        f"http://127.0.0.1:{settings.port}",
        f"http://{settings.host}:{settings.port}",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        *settings.parsed_cors_origins,
    }
    host_header = websocket.headers.get("host")
    if host_header:
        allowed_origins.add(f"http://{host_header}")
        allowed_origins.add(f"https://{host_header}")

    if origin and "*" not in allowed_origins and origin not in allowed_origins:
        logger.warning("WebSocket rejected: origin=%s, host=%s", origin, host_header)
        await websocket.close(code=1008)
        return

    await websocket.accept()
    approval_connections[session_id] = websocket
    logger.info("WebSocket connected for session %s", session_id)

    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action")
            msg_type = data.get("type")

            decision = None
            if action == "approve":
                decision = "approved"
            elif action == "reject":
                decision = "rejected"
            elif msg_type == "approval":
                decision = "approved" if data.get("approved") is True else "rejected"

            if decision:
                logger.info("Research plan %s via WebSocket for %s", decision, session_id)
                if session_id in sessions:
                    sessions[session_id]["approval_status"] = decision

                if _can_accept_approval(session_id):
                    get_runner().resolve_approval(session_id, decision)

                await websocket.send_json({"type": "approval_ack", "status": decision})

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for %s", session_id)
    finally:
        approval_connections.pop(session_id, None)


# --- Static Files (Frontend) ---

# Mount frontend static files – must be last to not shadow API routes
frontend_dir = Path(__file__).parent.parent / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


# --- Entry Point ---


def main(
    host: str | None = None,
    port: int | None = None,
    reload: bool = False,
) -> None:
    """Run the FastAPI server."""
    import uvicorn

    settings = get_settings()
    bind_host = host or settings.host
    bind_port = port or settings.port

    logging.basicConfig(level=logging.INFO)
    logger.info("Starting server on %s:%s", bind_host, bind_port)
    logger.info("Mode: %s", "demo" if settings.offline_demo else "live")
    logger.info("Search provider: %s", settings.search_provider)
    logger.info("Approval mode: %s", settings.approval_mode)

    run_kwargs: dict[str, Any] = {
        "host": bind_host,
        "port": bind_port,
        "reload": reload,
    }
    if reload:
        run_kwargs["reload_dirs"] = ["src"]
        run_kwargs["reload_excludes"] = [".venv", "__pycache__", "*.pyc"]

    uvicorn.run("src.api.server:app", **run_kwargs)


if __name__ == "__main__":
    main()
