"""Tests for the unified research-assistant CLI."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

from src.cli import main


class TestCLI:
    """Tests for `research-assistant` subcommands."""

    def test_run_demo_stdout(self, capsys):
        code = main(["run", "Edge AI inference", "--demo"])
        assert code == 0
        captured = capsys.readouterr()
        assert "# Edge AI inference" in captured.out

    def test_run_demo_exports_md_html_pdf(self, tmp_path: Path):
        md_path = tmp_path / "out.md"
        html_path = tmp_path / "out.html"
        pdf_path = tmp_path / "out.pdf"

        assert (
            main(["run", "Grid storage", "--demo", "--output", str(md_path), "--format", "md"]) == 0
        )
        assert "# Grid storage" in md_path.read_text(encoding="utf-8")

        assert (
            main(["run", "Grid storage", "--demo", "--output", str(html_path), "--format", "html"])
            == 0
        )
        assert "<html" in html_path.read_text(encoding="utf-8")

        assert (
            main(["run", "Grid storage", "--demo", "--output", str(pdf_path), "--format", "pdf"])
            == 0
        )
        assert pdf_path.read_bytes().startswith(b"%PDF-")

    def test_run_blank_topic_fails(self):
        assert main(["run", "   ", "--demo"]) == 2

    def test_benchmark_demo_cli(self, tmp_path: Path):
        out_csv = tmp_path / "cli_bench.csv"
        code = main(["benchmark", "--demo", "--indices", "0", "--output", str(out_csv)])
        assert code == 0
        assert out_csv.is_file()

    def test_run_returns_nonzero_on_pipeline_error(self, capsys):
        with patch("src.cli.run_research", new=AsyncMock(side_effect=RuntimeError("boom"))):
            code = main(["run", "Failing topic", "--demo"])
        assert code == 1
        assert "boom" in capsys.readouterr().err

    def test_benchmark_returns_nonzero_when_all_topics_fail(self, tmp_path: Path):
        out_csv = tmp_path / "empty_bench.csv"
        with patch("src.cli.run_benchmark", new=AsyncMock(return_value=[])):
            code = main(["benchmark", "--demo", "--indices", "0", "--output", str(out_csv)])
        assert code == 1
