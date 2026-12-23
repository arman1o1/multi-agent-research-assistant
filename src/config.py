"""Multi-Agent Research Assistant – Configuration."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv

load_dotenv()

try:
    from pydantic_settings import BaseSettings as _BaseSettings

    _HAS_PYDANTIC_SETTINGS = True
except ImportError:  # pragma: no cover - fallback for minimal test environments
    from pydantic import BaseModel as _BaseSettings  # type: ignore[assignment]

    _HAS_PYDANTIC_SETTINGS = False


def _env_overrides(field_names: tuple[str, ...]) -> dict[str, Any]:
    """Read matching uppercase environment variables when pydantic-settings is absent."""
    overrides: dict[str, Any] = {}
    for name in field_names:
        env_key = name.upper()
        if env_key in os.environ:
            overrides[name] = os.environ[env_key]
    return overrides


class Settings(_BaseSettings):
    """Application settings loaded from environment variables."""

    # API Keys
    google_api_key: str = ""
    tavily_api_key: str = ""

    # Model assignments – Gemini 4 Neon for planning/writing, Gemini Helium for the rest
    planner_model: str = "gemini-4-neon"
    researcher_model: str = "gemini-helium"
    critic_model: str = "gemini-helium"
    fact_checker_model: str = "gemini-helium"
    writer_model: str = "gemini-4-neon"
    evaluator_model: str = "gemini-helium"

    # Pipeline parameters
    max_research_iterations: int = 3
    max_search_results: int = 5
    max_content_chars: int = 15000  # truncation limit for document content
    approval_mode: bool = False
    offline_demo: bool = False

    # Database & runtime limits
    db_url: str = "sqlite+aiosqlite:///./data/sessions.db"
    max_sessions: int = 100
    workspace_dir: str = ""

    # Server
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"

    if not _HAS_PYDANTIC_SETTINGS:

        def __init__(self, **data: Any) -> None:
            merged = _env_overrides(tuple(type(self).model_fields.keys()))
            merged.update(data)
            super().__init__(**merged)

    @property
    def search_provider(self) -> str:
        """Determine search provider based on available API keys."""
        if self.tavily_api_key:
            return "tavily"
        return "duckduckgo"

    @property
    def parsed_cors_origins(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or [f"http://localhost:{self.port}", f"http://127.0.0.1:{self.port}"]

    model_config = {"env_file": ".env", "extra": "ignore"}


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    settings = Settings()

    # Set the Google API key in the environment for ADK to pick up
    if settings.google_api_key:
        os.environ["GOOGLE_API_KEY"] = settings.google_api_key

    return settings


def clear_settings_cache() -> None:
    """Clear the cached Settings singleton (useful for tests and CLI overrides)."""
    get_settings.cache_clear()
