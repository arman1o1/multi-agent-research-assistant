"""Agent definitions for the research pipeline."""

from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    """Lazily re-export ``root_agent`` for ADK CLI compatibility (`adk run`, `adk web`)."""
    if name == "root_agent":
        from src.agents.pipeline import root_agent

        return root_agent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
