"""ADK Runner wrapper – manages sessions, runs the pipeline, and yields events."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator

from src.config import get_settings

logger = logging.getLogger(__name__)

APP_NAME = "research_assistant"


@dataclass
class ResearchEvent:
    """A structured event from the research pipeline."""

    event_type: str  # "agent_event" | "pipeline_status"
    agent: str = ""
    stage: str = ""
    status: str = ""  # "running" | "complete" | "error" | "awaiting_approval"
    content: str = ""
    timestamp: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class _ApprovalMixin:
    """Shared async approval gate logic for live and offline runners."""

    def __init__(self) -> None:
        self._approvals: dict[str, asyncio.Event] = {}
        self._approval_decisions: dict[str, str] = {}

    def create_approval_event(self, session_id: str) -> asyncio.Event:
        """Create a new approval event for a session."""
        event = asyncio.Event()
        self._approvals[session_id] = event
        # Do not pop from self._approval_decisions here to avoid clearing pre-resolved approvals
        return event

    def resolve_approval(self, session_id: str, decision: str) -> None:
        """Resolve a pending approval event."""
        self._approval_decisions[session_id] = decision
        if session_id in self._approvals:
            self._approvals[session_id].set()

    async def wait_for_approval(self, session_id: str) -> str:
        """Wait for an approval decision."""
        if session_id in self._approval_decisions:
            self._approvals.pop(session_id, None)
            return self._approval_decisions.pop(session_id, "rejected")

        event = self._approvals.get(session_id)
        if not event:
            return "rejected"
        await event.wait()
        self._approvals.pop(session_id, None)
        return self._approval_decisions.pop(session_id, "rejected")

    def cleanup_session(self, session_id: str) -> None:
        """Drop any retained approval state for a finished or evicted session."""
        self._approvals.pop(session_id, None)
        self._approval_decisions.pop(session_id, None)


def _ensure_sqlite_parent_dir(db_url: str) -> None:
    """Create parent directory for file-backed SQLite URLs when applicable."""
    prefix = "sqlite+aiosqlite:///"
    if not db_url.startswith(prefix):
        return
    raw_path = db_url[len(prefix) :].split("?", 1)[0]
    if not raw_path or raw_path == ":memory:":
        return
    from pathlib import Path

    parent = Path(raw_path).parent
    if str(parent) not in ("", "."):
        parent.mkdir(parents=True, exist_ok=True)


class ResearchRunner(_ApprovalMixin):
    """Wraps ADK Runner for the research pipeline."""

    def __init__(self) -> None:
        super().__init__()
        from google.adk.runners import Runner
        from google.adk.sessions import DatabaseSessionService, InMemorySessionService

        from src.agents.pipeline import create_pipeline

        settings = get_settings()

        # Ensure parent directory exists for SQLite session DB
        _ensure_sqlite_parent_dir(settings.db_url)

        # Use DatabaseSessionService with SQLite for persistence
        self._session_service: Any
        try:
            self._session_service = DatabaseSessionService(db_url=settings.db_url)
        except Exception as e:
            logger.warning("Failed to init DatabaseSessionService: %s. Using in-memory.", e)
            self._session_service = InMemorySessionService()

        self._pipeline = create_pipeline()
        self._runner = Runner(
            node=self._pipeline,
            app_name=APP_NAME,
            session_service=self._session_service,
        )

    async def run_research(
        self,
        topic: str,
        user_id: str | None = None,
        session_id: str | None = None,
        mode: str = "auto",
    ) -> AsyncGenerator[ResearchEvent, None]:
        """Run the research pipeline on a topic, yielding events."""
        from google.genai import types

        user_id = user_id or f"user_{uuid.uuid4().hex[:8]}"
        session_id = session_id or f"session_{uuid.uuid4().hex[:8]}"

        # Create or get session
        session = await self._session_service.get_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id,
        )

        if session is None:
            session = await self._session_service.create_session(
                app_name=APP_NAME,
                user_id=user_id,
                session_id=session_id,
                state={
                    # Seed empty defaults for template variables referenced in agent
                    # instructions that won't exist on the first loop iteration.
                    "critique": "",
                    "findings_list": "[]",
                },
            )

        user_message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=f"Research this topic: {topic}")],
        )

        yield ResearchEvent(
            event_type="pipeline_status",
            status="started",
            content=f"Starting research on: {topic}",
            data={"session_id": session_id, "user_id": user_id, "topic": topic},
        )

        current_agent = ""
        completed = False

        try:
            async for event in self._runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=user_message,
            ):
                if completed:
                    continue

                author = getattr(event, "author", "") or ""

                if author and author != current_agent:
                    if current_agent:
                        yield ResearchEvent(
                            event_type="agent_event",
                            agent=current_agent,
                            status="complete",
                            content=f"{current_agent} finished.",
                        )

                        # Pause for approval after planner finishes in approval mode
                        if current_agent == "planner" and mode == "approval":
                            session_state = await self.get_session_state(user_id, session_id)
                            plan_content = session_state.get("research_plan", "No plan generated.")
                            yield ResearchEvent(
                                event_type="pipeline_status",
                                stage="Research Plan",
                                status="awaiting_approval",
                                content=plan_content,
                                data={"plan": plan_content, "session_id": session_id},
                            )
                            self.create_approval_event(session_id)
                            decision = await self.wait_for_approval(session_id)
                            if decision == "rejected":
                                yield ResearchEvent(
                                    event_type="pipeline_status",
                                    status="error",
                                    content="Research plan was rejected by the user.",
                                )
                                completed = True
                                break

                    current_agent = author
                    logger.info("Agent transition: %s", current_agent)
                    yield ResearchEvent(
                        event_type="agent_event",
                        agent=current_agent,
                        status="running",
                        content=f"{current_agent} started working...",
                    )

                if event.content and event.content.parts:
                    for part in event.content.parts:
                        text = getattr(part, "text", None)
                        if text:
                            yield ResearchEvent(
                                event_type="agent_event",
                                agent=author,
                                status="running",
                                content=text,
                            )

                        fn_call = getattr(part, "function_call", None)
                        if fn_call:
                            tool_name = getattr(fn_call, "name", "tool")
                            yield ResearchEvent(
                                event_type="agent_event",
                                agent=author,
                                status="running",
                                content=f"Calling {tool_name}...",
                            )

                if (
                    hasattr(event, "is_final_response")
                    and event.is_final_response()
                    and author == "writer"
                ):
                    final_text = ""
                    if event.content and event.content.parts:
                        text_parts = [
                            p.text
                            for p in event.content.parts
                            if isinstance(getattr(p, "text", None), str) and p.text
                        ]
                        final_text = "\n".join(text_parts)

                    yield ResearchEvent(
                        event_type="pipeline_status",
                        status="complete",
                        content="Research complete.",
                        data={"report": final_text, "session_id": session_id},
                    )
                    completed = True

            if not completed:
                logger.info("Event stream ended – checking session state for report")
                session = await self._session_service.get_session(
                    app_name=APP_NAME,
                    user_id=user_id,
                    session_id=session_id,
                )
                final_report = ""
                if session and session.state:
                    final_report = session.state.get("final_report", "")

                if current_agent:
                    yield ResearchEvent(
                        event_type="agent_event",
                        agent=current_agent,
                        status="complete",
                        content=f"{current_agent} finished.",
                    )

                yield ResearchEvent(
                    event_type="pipeline_status",
                    status="complete",
                    content="Research complete.",
                    data={"report": final_report, "session_id": session_id},
                )

        except Exception as e:
            logger.error("Pipeline error: %s", e, exc_info=True)
            yield ResearchEvent(
                event_type="pipeline_status",
                status="error",
                content=f"Pipeline error: {e}",
            )

    async def get_session_state(self, user_id: str, session_id: str) -> dict[str, Any]:
        """Get the current state of a research session."""
        session = await self._session_service.get_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id,
        )

        if session is None:
            return {"error": "Session not found"}

        return dict(session.state)


class OfflineDemoRunner(_ApprovalMixin):
    """Deterministic offline runner for demos, UI previews, and CI without API keys."""

    def __init__(self, step_delay: float = 0.0) -> None:
        super().__init__()
        self._step_delay = max(0.0, step_delay)
        self._states: dict[str, dict[str, Any]] = {}

    async def run_research(
        self,
        topic: str,
        user_id: str | None = None,
        session_id: str | None = None,
        mode: str = "auto",
    ) -> AsyncGenerator[ResearchEvent, None]:
        """Simulate the 5-agent research pipeline deterministically offline."""
        user_id = user_id or f"user_{uuid.uuid4().hex[:8]}"
        session_id = session_id or f"session_{uuid.uuid4().hex[:8]}"

        plan = (
            f"## Research Plan: {topic}\n\n"
            f"1. Foundational concepts and historical context of {topic}.\n"
            f"2. Current technical state, key benchmarks, and adoption trends.\n"
            f"3. Open challenges, trade-offs, and future outlook."
        )
        report = (
            f"# {topic}\n\n"
            f"## Executive Summary\n\n"
            f"This offline demo report synthesizes key technical perspectives on **{topic}** "
            f"using the 5-agent workflow (Planner, Researcher, Critic, Fact-Checker, Writer) "
            f"[[1]](https://example.org/overview).\n\n"
            f"## Key Findings\n\n"
            f"- Core mechanisms and architectural foundations are well established "
            f"[[1]](https://example.org/overview).\n"
            f"- Recent evaluations highlight measurable efficiency and reliability trade-offs "
            f"[[2]](https://example.org/benchmarks).\n\n"
            f"> Note: Generated in deterministic offline demo mode without external API calls.\n\n"
            f"## Conclusion\n\n"
            f"Continued empirical evaluation will guide practical adoption of {topic}.\n\n"
            f"## Sources\n\n"
            f"1. [Overview of {topic}](https://example.org/overview)\n"
            f"2. [Benchmark Analysis for {topic}](https://example.org/benchmarks)\n"
        )
        self._states[session_id] = {
            "topic": topic,
            "research_plan": plan,
            "final_report": report,
        }

        yield ResearchEvent(
            event_type="pipeline_status",
            status="started",
            content=f"Starting offline demo research on: {topic}",
            data={"session_id": session_id, "user_id": user_id, "topic": topic},
        )

        # Stage 1: Planner
        yield ResearchEvent(
            event_type="agent_event",
            agent="planner",
            status="running",
            content="planner started working...",
        )
        if self._step_delay:
            await asyncio.sleep(self._step_delay)
        yield ResearchEvent(
            event_type="agent_event",
            agent="planner",
            status="complete",
            content="planner finished.",
        )

        if mode == "approval":
            yield ResearchEvent(
                event_type="pipeline_status",
                stage="Research Plan",
                status="awaiting_approval",
                content=plan,
                data={"plan": plan, "session_id": session_id},
            )
            self.create_approval_event(session_id)
            decision = await self.wait_for_approval(session_id)
            if decision == "rejected":
                yield ResearchEvent(
                    event_type="pipeline_status",
                    status="error",
                    content="Research plan was rejected by the user.",
                )
                return

        # Stages 2-5: Researcher -> Critic -> Fact-Checker -> Writer
        for agent_name, note in (
            ("researcher", "Calling search_web..."),
            ("critic", "Calling escalate_research..."),
            ("fact_checker", "Calling search_web..."),
            ("writer", "Synthesizing cited Markdown report..."),
        ):
            yield ResearchEvent(
                event_type="agent_event",
                agent=agent_name,
                status="running",
                content=note,
            )
            if self._step_delay:
                await asyncio.sleep(self._step_delay)
            yield ResearchEvent(
                event_type="agent_event",
                agent=agent_name,
                status="complete",
                content=f"{agent_name} finished.",
            )

        yield ResearchEvent(
            event_type="pipeline_status",
            status="complete",
            content="Research complete.",
            data={"report": report, "session_id": session_id},
        )

    async def get_session_state(self, user_id: str, session_id: str) -> dict[str, Any]:
        """Return the stored offline session state."""
        state = self._states.get(session_id)
        if state is None:
            return {"error": "Session not found"}
        return dict(state)

    def cleanup_session(self, session_id: str) -> None:
        """Drop approval and in-memory state for a finished or evicted session."""
        super().cleanup_session(session_id)
        self._states.pop(session_id, None)


async def run_research(topic: str, *, demo: bool = False) -> str:
    """Convenience function: run research and return the final report."""
    use_demo = demo or get_settings().offline_demo
    runner: ResearchRunner | OfflineDemoRunner = (
        OfflineDemoRunner() if use_demo else ResearchRunner()
    )
    final_report = ""

    async for event in runner.run_research(topic):
        if event.event_type == "pipeline_status":
            if event.status == "error":
                raise RuntimeError(event.content or "Research pipeline failed.")
            if event.status == "complete":
                final_report = event.data.get("report", "")

    return final_report
