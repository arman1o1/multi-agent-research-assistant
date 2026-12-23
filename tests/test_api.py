"""Tests for the FastAPI server endpoints, SSE streaming, approval flow, and export module."""

from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from src.api import server
from src.config import clear_settings_cache


@pytest.fixture
def client(monkeypatch):
    """Create an isolated TestClient backed by OfflineDemoRunner."""
    monkeypatch.setenv("OFFLINE_DEMO", "true")
    clear_settings_cache()
    server.reset_server_state()

    with TestClient(server.app) as test_client:
        yield test_client

    server.reset_server_state()
    clear_settings_cache()


def _wait_for_status(client: TestClient, session_id: str, expected: str, timeout: float = 3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/research/{session_id}")
        if resp.status_code == 200 and resp.json()["status"] == expected:
            return resp.json()
        time.sleep(0.02)
    return client.get(f"/api/research/{session_id}").json()


class TestHealthAndValidation:
    """Tests for /api/health and request validation."""

    def test_health_endpoint(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["version"] == server.APP_VERSION
        assert body["mode"] == "demo"

    def test_blank_topic_rejected(self, client):
        resp = client.post("/api/research", json={"topic": "   ", "mode": "auto"})
        assert resp.status_code == 422

    def test_invalid_mode_rejected(self, client):
        resp = client.post("/api/research", json={"topic": "AI safety", "mode": "invalid"})
        assert resp.status_code == 422


class TestResearchEndpoints:
    """Tests for the research API endpoints."""

    def test_start_research_and_download_reports(self, client):
        """End-to-end offline demo run produces Markdown, HTML, and PDF reports."""
        response = client.post(
            "/api/research",
            json={"topic": "Quantum computing", "mode": "auto"},
        )
        assert response.status_code == 200
        data = response.json()
        session_id = data["session_id"]
        assert data["status"] == "started"
        assert data["topic"] == "Quantum computing"

        final = _wait_for_status(client, session_id, "complete")
        assert final["status"] == "complete"
        assert final["report"]
        assert final["event_count"] > 0

        # Markdown export
        md_resp = client.get(f"/api/research/{session_id}/report")
        assert md_resp.status_code == 200
        assert "# Quantum computing" in md_resp.text

        # HTML export
        html_resp = client.get(f"/api/research/{session_id}/report/html")
        assert html_resp.status_code == 200
        assert "<html" in html_resp.text

        # PDF export
        pdf_resp = client.get(f"/api/research/{session_id}/report/pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.content.startswith(b"%PDF-")

    def test_sse_stream_emits_events_until_complete(self, client):
        """GET /api/research/{id}/stream streams JSON SSE events cleanly."""
        start = client.post("/api/research", json={"topic": "Fusion energy", "mode": "auto"})
        session_id = start.json()["session_id"]

        events = []
        with client.stream("GET", f"/api/research/{session_id}/stream") as stream:
            assert stream.status_code == 200
            for line in stream.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))

        assert any(e["type"] == "agent_event" and e["agent"] == "planner" for e in events)
        assert events[-1]["type"] == "pipeline_status"
        assert events[-1]["status"] == "complete"

    def test_approval_mode_approve_and_reject(self, client):
        """Approval mode pauses after planner and resumes on PATCH approval."""
        # Approve path
        start = client.post("/api/research", json={"topic": "CRISPR", "mode": "approval"})
        sid_ok = start.json()["session_id"]

        patch_resp = client.patch(f"/api/research/{sid_ok}", json={"approved": True})
        assert patch_resp.status_code == 200
        assert patch_resp.json()["status"] == "approved"
        final_ok = _wait_for_status(client, sid_ok, "complete")
        assert final_ok["status"] == "complete"

        # Reject path
        start_rej = client.post("/api/research", json={"topic": "Mars", "mode": "approval"})
        sid_rej = start_rej.json()["session_id"]

        rej_resp = client.patch(f"/api/research/{sid_rej}", json={"approved": False})
        assert rej_resp.status_code == 200
        assert rej_resp.json()["status"] == "rejected"
        final_rej = _wait_for_status(client, sid_rej, "error")
        assert final_rej["status"] == "error"

    def test_cancel_research(self, client):
        """POST /api/research/{id}/cancel cancels an active approval-mode session."""
        start = client.post("/api/research", json={"topic": "Battery tech", "mode": "approval"})
        sid = start.json()["session_id"]

        cancel_resp = client.post(f"/api/research/{sid}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["status"] == "cancelled"

        status = client.get(f"/api/research/{sid}").json()
        assert status["status"] == "error"

    def test_get_nonexistent_session(self, client):
        """GET /api/research/invalid returns 404."""
        response = client.get("/api/research/nonexistent_session")
        assert response.status_code == 404

    def test_get_report_before_completion(self, client):
        """Report and PDF endpoints return 404 while paused in approval mode."""
        start_response = client.post(
            "/api/research",
            json={"topic": "Test topic", "mode": "approval"},
        )
        session_id = start_response.json()["session_id"]

        assert client.get(f"/api/research/{session_id}/report").status_code == 404
        assert client.get(f"/api/research/{session_id}/report/pdf").status_code == 404

        client.post(f"/api/research/{session_id}/cancel")

    def test_session_eviction_respects_max_sessions(self, client, monkeypatch):
        """Completed sessions are evicted when MAX_SESSIONS is reached."""
        monkeypatch.setenv("MAX_SESSIONS", "2")
        clear_settings_cache()

        ids = []
        for idx in range(3):
            r = client.post("/api/research", json={"topic": f"Topic {idx}", "mode": "auto"})
            sid = r.json()["session_id"]
            ids.append(sid)
            _wait_for_status(client, sid, "complete")

        assert len(server.sessions) <= 2

    def test_websocket_rejects_unknown_session(self, client):
        """WebSocket closes connections for unknown session IDs."""
        from starlette.websockets import WebSocketDisconnect

        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/unknown_session"):
                pass

    def test_non_ascii_topic_slug_is_header_safe(self):
        """_slugify_topic strips non-ASCII characters for HTTP Content-Disposition."""
        slug = server._slugify_topic("Café résumé \u2014 αβγ")
        assert slug.isascii()
        assert slug == "caf_rsum"


class TestExport:
    """Tests for the export module."""

    def test_markdown_to_html(self):
        """Markdown converts to styled HTML."""
        from src.api.export import markdown_to_html

        html = markdown_to_html("# Hello\n\nThis is a **test**.")
        assert "<h1" in html
        assert "<strong>test</strong>" in html
        assert "Inter" in html

    def test_markdown_to_html_sanitizes_xss_and_preserves_markdown(self):
        """markdown_to_html strips script/event/js-URI payloads while keeping safe Markdown."""
        from src.api.export import markdown_to_html

        md = (
            "# Report Heading\n\n"
            "<script>alert('xss')</script>\n\n"
            '<img src="x" onerror="alert(1)" alt="pic">\n\n'
            "[Bad](javascript:alert(1)) and [Good](https://example.org)\n\n"
            "```python\nprint('ok')\n```\n\n"
            "| A | B |\n|---|---|\n| 1 | 2 |\n"
        )
        html = markdown_to_html(md)

        assert "<script" not in html.lower()
        assert "alert('xss')" not in html
        assert "onerror" not in html.lower()
        assert "javascript:" not in html.lower()
        assert 'href="https://example.org"' in html
        assert 'rel="noopener noreferrer"' in html
        assert 'id="report-heading"' in html
        assert 'class="language-python"' in html
        assert "<table>" in html and "<td>1</td>" in html

    def test_export_pdf_returns_valid_pdf_bytes(self):
        """export_pdf returns bytes starting with %PDF- and handles Unicode & blockquotes."""
        from src.api.export import export_pdf

        md = (
            "# Quantum \u2014 Overview \u2014 Part 2\n\n"
            "## Findings\n\n"
            "- Verified claim ✅ [[1]](https://example.org)\n\n"
            "> " + ("Long quoted sentence for wrapping. " * 20) + "\n\n"
            "---\n\n"
            "Conclusion text.\n"
        )
        pdf_bytes = export_pdf(md)
        assert isinstance(pdf_bytes, bytes)
        assert pdf_bytes.startswith(b"%PDF-")
        assert len(pdf_bytes) > 500
