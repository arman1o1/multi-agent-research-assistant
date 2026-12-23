"""Unified CLI entry point for Multi-Agent Research Assistant."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from src.api.export import export_pdf, markdown_to_html
from src.api.runner import run_research
from src.config import clear_settings_cache
from src.eval.benchmark import DEFAULT_OUTPUT, load_topics, run_benchmark


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on Windows cp1252 consoles when printing reports."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="research-assistant",
        description="Multi-Agent Research Assistant CLI (serve, run, benchmark).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # serve
    serve_p = subparsers.add_parser("serve", help="Start the FastAPI web server and dashboard.")
    serve_p.add_argument("--host", default=None, help="Host to bind (default from settings).")
    serve_p.add_argument("--port", type=int, default=None, help="Port to bind.")
    serve_p.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload.")
    serve_p.add_argument(
        "--demo",
        action="store_true",
        help="Run with deterministic offline demo runner (no API keys required).",
    )

    # run
    run_p = subparsers.add_parser("run", help="Run a single research query from the terminal.")
    run_p.add_argument("topic", help="Research topic to investigate.")
    run_p.add_argument(
        "--demo",
        action="store_true",
        help="Run in deterministic offline demo mode without API keys.",
    )
    run_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output file path (prints Markdown to stdout if omitted).",
    )
    run_p.add_argument(
        "--format",
        choices=["md", "html", "pdf"],
        default="md",
        help="Output format when writing to --output (default: md).",
    )

    # benchmark
    bench_p = subparsers.add_parser("benchmark", help="Run the evaluation benchmark suite.")
    bench_p.add_argument(
        "--complexity",
        choices=["easy", "medium", "hard"],
        default=None,
        help="Filter topics by complexity level.",
    )
    bench_p.add_argument(
        "--indices",
        type=int,
        nargs="+",
        default=None,
        help="0-based indices of topics to run.",
    )
    bench_p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT}).",
    )
    bench_p.add_argument(
        "--demo",
        action="store_true",
        help="Run in deterministic offline demo mode without API keys.",
    )

    return parser


def _handle_run(args: argparse.Namespace) -> int:
    topic = args.topic.strip()
    if not topic:
        print("Error: topic cannot be empty.", file=sys.stderr)
        return 2

    try:
        report = asyncio.run(run_research(topic, demo=args.demo))
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.output is None:
        print(report)
        return 0

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "pdf":
        output_path.write_bytes(export_pdf(report))
    elif args.format == "html":
        output_path.write_text(markdown_to_html(report), encoding="utf-8")
    else:
        output_path.write_text(report, encoding="utf-8")

    print(f"Report written to {output_path}")
    return 0


def _handle_benchmark(args: argparse.Namespace) -> int:
    topics = load_topics(complexity=args.complexity, indices=args.indices)
    if not topics:
        print("No topics matched the given filters.", file=sys.stderr)
        return 1

    results = asyncio.run(run_benchmark(topics, output_path=args.output, demo=args.demo))
    if not results:
        print("Error: all benchmark topics failed.", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``research-assistant``."""
    _configure_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        if args.demo:
            os.environ["OFFLINE_DEMO"] = "true"
            clear_settings_cache()
        from src.api.server import main as serve_main

        serve_main(host=args.host, port=args.port, reload=args.reload)
        return 0

    if args.command == "run":
        return _handle_run(args)

    if args.command == "benchmark":
        return _handle_benchmark(args)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
