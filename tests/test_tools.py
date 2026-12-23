"""Tests for tool modules: search, documents, and state tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.config import clear_settings_cache

# --- Search Tool Tests ---


class TestSearchWeb:
    """Tests for the search_web function."""

    @patch("src.tools.search._get_provider", return_value="duckduckgo")
    @patch("src.tools.search._search_duckduckgo")
    def test_duckduckgo_search_returns_results(self, mock_ddg, mock_provider):
        """DuckDuckGo search returns normalized results."""
        mock_ddg.return_value = [
            {
                "title": "Test Article",
                "url": "https://example.com",
                "snippet": "A test snippet",
                "source": "duckduckgo",
            }
        ]

        from src.tools.search import search_web

        result = json.loads(search_web("test query", max_results=1))

        assert "results" in result
        assert len(result["results"]) == 1
        assert result["results"][0]["title"] == "Test Article"
        assert result["results"][0]["source"] == "duckduckgo"
        assert result["provider"] == "duckduckgo"

    @patch("src.tools.search._get_provider", return_value="tavily")
    @patch("src.tools.search._search_tavily")
    def test_tavily_search_returns_results(self, mock_tavily, mock_provider):
        """Tavily search returns normalized results."""
        mock_tavily.return_value = [
            {
                "title": "Tavily Result",
                "url": "https://tavily.com",
                "snippet": "Tavily content",
                "source": "tavily",
            }
        ]

        from src.tools.search import search_web

        result = json.loads(search_web("test query"))

        assert result["provider"] == "tavily"
        assert len(result["results"]) == 1

    @patch("src.tools.search._get_provider", return_value="tavily")
    @patch("src.tools.search._search_tavily", side_effect=Exception("API error"))
    @patch("src.tools.search._search_duckduckgo")
    def test_tavily_failure_falls_back_to_duckduckgo(self, mock_ddg, mock_tavily, mock_provider):
        """When Tavily fails, falls back to DuckDuckGo and reports duckduckgo provider."""
        mock_ddg.return_value = [
            {
                "title": "Fallback",
                "url": "https://ddg.co",
                "snippet": "FB",
                "source": "duckduckgo",
            }
        ]

        from src.tools.search import search_web

        result = json.loads(search_web("test"))

        assert len(result["results"]) == 1
        assert result["provider"] == "duckduckgo"
        mock_ddg.assert_called_once()

    @patch("src.tools.search._get_provider", return_value="duckduckgo")
    @patch("src.tools.search._search_duckduckgo", side_effect=Exception("Network error"))
    def test_search_failure_returns_error(self, mock_ddg, mock_provider):
        """Search failure returns error in JSON."""
        from src.tools.search import search_web

        result = json.loads(search_web("test"))

        assert "error" in result
        assert result["results"] == []

    def test_empty_query_returns_error(self):
        """Blank query returns structured JSON error without calling providers."""
        from src.tools.search import search_web

        result = json.loads(search_web("   "))
        assert "error" in result
        assert result["results"] == []

    @patch("src.tools.search._get_provider", return_value="duckduckgo")
    @patch("src.tools.search._search_duckduckgo", return_value=[])
    def test_max_results_clamped(self, mock_ddg, mock_provider):
        """max_results is clamped to [1, 25]."""
        from src.tools.search import search_web

        search_web("query", max_results=0)
        assert mock_ddg.call_args[0][1] == 1

        search_web("query", max_results=999)
        assert mock_ddg.call_args[0][1] == 25

    def test_invalid_max_results_returns_error(self):
        """Non-numeric max_results returns structured JSON error."""
        from src.tools.search import search_web

        result = json.loads(search_web("query", max_results="invalid"))  # type: ignore[arg-type]
        assert "error" in result
        assert result["results"] == []


# --- Document Tool Tests ---


class TestReadWebpage:
    """Tests for the read_webpage function and SSRF validation."""

    def test_ssrf_blocks_non_http_and_private_targets(self):
        """Disallowed schemes, localhost, and private/metadata IPs are rejected."""
        from src.tools.documents import read_webpage

        for bad_url in (
            "file:///etc/passwd",
            "ftp://example.com/file",
            "http://localhost:8000/api/health",
            "http://127.0.0.1:8000/secret",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://100.64.0.1/cgnat",
            "http://[::ffff:127.0.0.1]/secret",
            "http://[::ffff:100.64.0.1]/cgnat",
            "http://127.0.0.1:99999/badport",
            "http://metadata.google.internal/computeMetadata/v1/",
        ):
            result = read_webpage(bad_url)
            assert result.startswith("Error:"), f"Expected SSRF block for {bad_url}, got {result}"

    def test_ssrf_blocks_dns_failure_fail_closed(self):
        """Unresolvable hosts fail closed in validate_public_url."""
        import socket

        from src.tools.documents import validate_public_url

        with patch("src.tools.documents.socket.getaddrinfo", side_effect=socket.gaierror("fail")):
            result = validate_public_url("https://nonexistent.invalid/")
            assert result is not None and result.startswith("Error:")

    def test_ssrf_blocks_redirect_to_private_ip(self):
        """3xx redirect targeting loopback/metadata IP is blocked before following."""
        import httpx

        from src.tools.documents import read_webpage

        redirect_resp = httpx.Response(
            302, headers={"location": "http://169.254.169.254/latest/meta-data/"}
        )
        fake_addr = [(2, 1, 6, "", ("93.184.216.34", 443))]
        with (
            patch("src.tools.documents.socket.getaddrinfo", return_value=fake_addr),
            patch("httpx.Client.get", return_value=redirect_resp) as mock_get,
        ):
            result = read_webpage("https://example.com/start")
            assert "Access denied" in result
            mock_get.assert_called_once()

    def test_ssrf_blocks_dns_resolving_to_private_ip(self):
        """Public-looking hostname resolving to loopback is blocked."""
        from src.tools.documents import read_webpage

        fake_addr = [(2, 1, 6, "", ("127.0.0.1", 80))]
        with patch("src.tools.documents.socket.getaddrinfo", return_value=fake_addr):
            result = read_webpage("https://rebind.example.com/data")
            assert "Access denied" in result

    def test_fetch_failure_returns_error(self):
        """Returns error message when URL can't be fetched."""
        with (
            patch("src.tools.documents.validate_public_url", return_value=None),
            patch("src.tools.documents._fetch_public_html", return_value=(None, None)),
        ):
            from src.tools.documents import read_webpage

            result = read_webpage("https://nonexistent.example.com")
            assert "Error" in result

    def test_successful_extraction(self):
        """Returns extracted text on success."""
        fake_traf = SimpleNamespace(
            extract=MagicMock(return_value="Extracted content here"),
        )
        with (
            patch("src.tools.documents.validate_public_url", return_value=None),
            patch(
                "src.tools.documents._fetch_public_html",
                return_value=("<html>content</html>", None),
            ),
            patch.dict(sys.modules, {"trafilatura": fake_traf}),
        ):
            from src.tools.documents import read_webpage

            result = read_webpage("https://example.com")
            assert result == "Extracted content here"

    def test_content_truncation(self):
        """Long content is truncated to max_content_chars."""
        fake_traf = SimpleNamespace(
            extract=MagicMock(return_value="x" * 20000),
        )
        with (
            patch("src.tools.documents.validate_public_url", return_value=None),
            patch(
                "src.tools.documents._fetch_public_html",
                return_value=("<html>long content</html>", None),
            ),
            patch.dict(sys.modules, {"trafilatura": fake_traf}),
        ):
            from src.tools.documents import read_webpage

            result = read_webpage("https://example.com")
            assert "truncated" in result


class TestReadPdf:
    """Tests for the read_pdf function."""

    def test_missing_file_returns_error(self):
        """Returns error for missing PDF file."""
        from src.tools.documents import read_pdf

        result = read_pdf("./nonexistent/file.pdf")
        assert "Error" in result

    def test_path_traversal_returns_error(self):
        """Returns access denied for files outside the workspace."""
        from src.tools.documents import read_pdf

        result = read_pdf("../../../sensitive_file.pdf")
        assert "Access denied" in result

    def test_non_pdf_extension_returns_error(self, tmp_path: Path, monkeypatch):
        """Rejects non-PDF files even within workspace."""
        monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
        clear_settings_cache()
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("hello", encoding="utf-8")

        from src.tools.documents import read_pdf

        try:
            result = read_pdf(str(txt_file))
            assert "must be a PDF" in result
        finally:
            clear_settings_cache()

    def test_valid_pdf_in_workspace_extracts_text(self, tmp_path: Path, monkeypatch):
        """Extracts text from a PDF inside the configured workspace."""
        monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path))
        clear_settings_cache()
        pdf_file = tmp_path / "paper.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n")

        fake_page = MagicMock()
        fake_page.get_text.return_value = "Quantum error correction overview."
        fake_doc = MagicMock()
        fake_doc.__iter__.return_value = iter([fake_page])
        fake_pymupdf = SimpleNamespace(open=MagicMock(return_value=fake_doc))

        from src.tools.documents import read_pdf

        try:
            with patch.dict(sys.modules, {"pymupdf": fake_pymupdf}):
                result = read_pdf(str(pdf_file))
            assert "Page 1" in result
            assert "Quantum error correction" in result
            fake_doc.close.assert_called_once()
        finally:
            clear_settings_cache()


# --- State Tool Tests ---


class TestStateTools:
    """Tests for state management tools."""

    def _make_tool_context(self) -> MagicMock:
        """Create a mock ToolContext with a dict-backed state."""
        ctx = MagicMock()
        ctx.state = {}
        ctx.actions = MagicMock()
        return ctx

    def test_save_finding_creates_list(self):
        """First save_finding creates the findings list."""
        from src.tools.state_tools import save_finding

        ctx = self._make_tool_context()
        result = save_finding("Title", "Content", "https://src.com", ctx)

        assert "1" in result
        findings = json.loads(ctx.state["findings_list"])
        assert len(findings) == 1
        assert findings[0]["title"] == "Title"

    def test_save_finding_appends(self):
        """Subsequent save_finding calls append to existing list."""
        from src.tools.state_tools import save_finding

        ctx = self._make_tool_context()
        save_finding("First", "Content1", "https://a.com", ctx)
        save_finding("Second", "Content2", "https://b.com", ctx)

        findings = json.loads(ctx.state["findings_list"])
        assert len(findings) == 2

    def test_get_findings_empty(self):
        """get_findings returns message when no findings exist."""
        from src.tools.state_tools import get_findings

        ctx = self._make_tool_context()
        result = get_findings(ctx)
        assert "No findings" in result

    def test_get_findings_handles_malformed_json(self):
        """Malformed JSON in findings_list recovers cleanly."""
        from src.tools.state_tools import get_findings

        ctx = self._make_tool_context()
        ctx.state["findings_list"] = "{bad-json"
        assert "No findings" in get_findings(ctx)

    def test_get_findings_returns_data(self):
        """get_findings returns saved findings as JSON."""
        from src.tools.state_tools import get_findings, save_finding

        ctx = self._make_tool_context()
        save_finding("Test", "Data", "https://x.com", ctx)
        result = get_findings(ctx)

        parsed = json.loads(result)
        assert len(parsed) == 1

    def test_escalate_research_sets_flag(self):
        """escalate_research sets actions.escalate to True."""
        from src.tools.state_tools import escalate_research

        ctx = self._make_tool_context()
        result = escalate_research("Research is sufficient", ctx)

        assert ctx.actions.escalate is True
        assert ctx.state["escalation_reason"] == "Research is sufficient"
        assert "ended" in result.lower()
