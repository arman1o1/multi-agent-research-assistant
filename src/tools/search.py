"""Web search tool with Tavily primary + DuckDuckGo fallback."""

from __future__ import annotations

import json
import logging
from typing import Any

from src.config import get_settings

logger = logging.getLogger(__name__)

_provider_logged = False
_tavily_warned = False
_MAX_ALLOWED_RESULTS = 25


def _get_provider() -> str:
    """Determine and log the active search provider (once)."""
    global _provider_logged
    provider = get_settings().search_provider
    if not _provider_logged:
        logger.info("Search provider: %s", provider)
        _provider_logged = True
    return provider


def _search_tavily(query: str, max_results: int) -> list[dict[str, Any]]:
    """Search using Tavily API."""
    from tavily import TavilyClient

    settings = get_settings()
    client = TavilyClient(api_key=settings.tavily_api_key)
    response = client.search(query=query, max_results=max_results)

    return [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("content", ""),
            "source": "tavily",
        }
        for r in response.get("results", [])
    ]


def _search_duckduckgo(query: str, max_results: int) -> list[dict[str, Any]]:
    """Search using DuckDuckGo (free, no API key)."""
    ddgs_cls: Any
    try:
        from ddgs import DDGS as _ddgs_cls

        ddgs_cls = _ddgs_cls
    except ImportError:
        from duckduckgo_search import DDGS as _legacy_ddgs_cls

        ddgs_cls = _legacy_ddgs_cls

    results: list[dict[str, Any]] = []
    ddgs = ddgs_cls()
    if hasattr(ddgs, "__enter__"):
        with ddgs as client:
            raw_results = client.text(query, max_results=max_results)
    else:
        raw_results = ddgs.text(query, max_results=max_results)

    for r in raw_results:
        results.append(
            {
                "title": r.get("title", ""),
                "url": r.get("href", ""),
                "snippet": r.get("body", ""),
                "source": "duckduckgo",
            }
        )
    return results


def search_web(query: str, max_results: int = 5) -> str:
    """Search the web for information on a topic.

    Args:
        query: The search query string.
        max_results: Maximum number of results to return (default 5, clamped to 1..25).

    Returns:
        JSON string containing search results with title, url, and snippet.
    """
    global _tavily_warned

    cleaned_query = query.strip()
    if not cleaned_query:
        return json.dumps({"error": "Search query cannot be empty.", "results": []})

    try:
        parsed_max_results = int(max_results)
    except (TypeError, ValueError):
        return json.dumps({"error": f"Invalid max_results value: {max_results!r}.", "results": []})

    clamped_results = max(1, min(parsed_max_results, _MAX_ALLOWED_RESULTS))
    provider = _get_provider()
    actual_provider = provider

    try:
        if provider == "tavily":
            results = _search_tavily(cleaned_query, clamped_results)
        else:
            results = _search_duckduckgo(cleaned_query, clamped_results)
    except Exception as e:
        # If Tavily fails, try DuckDuckGo as emergency fallback
        if provider == "tavily":
            if not _tavily_warned:
                logger.warning("Tavily unavailable (%s), falling back to DuckDuckGo", e)
                _tavily_warned = True
            try:
                results = _search_duckduckgo(cleaned_query, clamped_results)
                actual_provider = "duckduckgo"
            except Exception as e2:
                logger.error("DuckDuckGo fallback also failed: %s", e2)
                return json.dumps(
                    {
                        "error": f"Tavily error ({e}) and DuckDuckGo fallback error ({e2})",
                        "results": [],
                    }
                )
        else:
            logger.error("Search failed with %s: %s", provider, e)
            return json.dumps({"error": str(e), "results": []})

    return json.dumps({"results": results, "provider": actual_provider, "query": cleaned_query})
