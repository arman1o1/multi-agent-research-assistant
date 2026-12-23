"""Tests for agent creation, routing logic, and pipeline assembly."""

from __future__ import annotations

import importlib.util
import sys
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

from src.agents import critic as critic_mod
from src.agents import fact_checker as fact_checker_mod
from src.agents import pipeline as pipeline_mod
from src.agents import planner as planner_mod
from src.agents import researcher as researcher_mod
from src.agents import writer as writer_mod

_HAS_ADK = importlib.util.find_spec("google.adk") is not None


def _mock_settings(**overrides: Any) -> MagicMock:
    """Create a mock Settings with sensible defaults."""
    s = MagicMock()
    s.planner_model = overrides.get("planner_model", "gemini-4-neon")
    s.researcher_model = overrides.get("researcher_model", "gemini-helium")
    s.critic_model = overrides.get("critic_model", "gemini-helium")
    s.fact_checker_model = overrides.get("fact_checker_model", "gemini-helium")
    s.writer_model = overrides.get("writer_model", "gemini-4-neon")
    s.max_research_iterations = overrides.get("max_research_iterations", 3)
    return s


def _make_stub_adk_modules() -> dict[str, ModuleType]:
    """Build lightweight google.adk stubs so agent tests run even without google-adk installed."""

    class _StubLlmAgent:
        def __init__(
            self,
            *,
            name: str,
            model: str,
            instruction: str,
            description: str = "",
            tools: list[Any] | None = None,
            output_key: str = "",
        ) -> None:
            self.name = name
            self.model = model
            self.instruction = instruction
            self.description = description
            self.tools = tools or []
            self.output_key = output_key

        def __repr__(self) -> str:
            return f"LlmAgent(name={self.name!r})"

    class _StubWorkflow:
        def __init__(self, *, name: str, description: str, edges: list[Any]) -> None:
            self.name = name
            self.description = description
            self.edges = edges

    class _StubEventActions:
        def __init__(self, *, route: str | None = None) -> None:
            self.route = route

    class _StubEvent:
        def __init__(self, *, actions: _StubEventActions | None = None) -> None:
            self.actions = actions

    google_mod = sys.modules.get("google") or ModuleType("google")
    adk_mod = ModuleType("google.adk")
    adk_mod.Workflow = _StubWorkflow  # type: ignore[attr-defined]
    adk_mod.Context = object  # type: ignore[attr-defined]

    agents_mod = ModuleType("google.adk.agents")
    agents_mod.LlmAgent = _StubLlmAgent  # type: ignore[attr-defined]

    events_mod = ModuleType("google.adk.events")
    events_mod.Event = _StubEvent  # type: ignore[attr-defined]

    event_actions_mod = ModuleType("google.adk.events.event_actions")
    event_actions_mod.EventActions = _StubEventActions  # type: ignore[attr-defined]

    workflow_mod = ModuleType("google.adk.workflow")
    workflow_mod.node = lambda fn: fn  # type: ignore[attr-defined]

    return {
        "google": google_mod,
        "google.adk": adk_mod,
        "google.adk.agents": agents_mod,
        "google.adk.events": events_mod,
        "google.adk.events.event_actions": event_actions_mod,
        "google.adk.workflow": workflow_mod,
    }


def _adk_context():
    if _HAS_ADK:
        return patch.dict(sys.modules, {})
    return patch.dict(sys.modules, _make_stub_adk_modules())


class TestRouteResearchLogic:
    """Tests for decide_research_route iteration bounds and escalation."""

    def test_caps_passes_at_max_iterations(self):
        """max_iterations=3 allows exactly 3 passes (continue, continue, complete)."""
        state: dict[str, Any] = {}
        assert pipeline_mod.decide_research_route(state, max_iterations=3) == "continue"
        assert state["research_iteration"] == 1
        assert pipeline_mod.decide_research_route(state, max_iterations=3) == "continue"
        assert state["research_iteration"] == 2
        assert pipeline_mod.decide_research_route(state, max_iterations=3) == "complete"
        assert state["research_iteration"] == 3

    def test_single_iteration_completes_after_first_pass(self):
        """max_iterations=1 completes immediately after pass 1."""
        state: dict[str, Any] = {}
        assert pipeline_mod.decide_research_route(state, max_iterations=1) == "complete"

    def test_escalation_completes_early(self):
        """Explicit escalation_reason exits the loop on the first pass."""
        state: dict[str, Any] = {"escalation_reason": "Coverage is complete."}
        assert pipeline_mod.decide_research_route(state, max_iterations=3) == "complete"


class TestAgentCreation:
    """Tests that agents are created with correct configuration."""

    def test_planner_agent_config(self):
        """Planner uses pro model and has no tools."""
        with (
            _adk_context(),
            patch.object(planner_mod, "get_settings", return_value=_mock_settings()),
        ):
            agent = planner_mod.create_planner_agent()

        assert agent.name == "planner"
        assert agent.model == "gemini-4-neon"
        assert agent.output_key == "research_plan"
        assert not agent.tools

    def test_researcher_agent_has_tools(self):
        """Researcher has search, read, and state tools."""
        with (
            _adk_context(),
            patch.object(researcher_mod, "get_settings", return_value=_mock_settings()),
        ):
            agent = researcher_mod.create_researcher_agent()

        assert agent.name == "researcher"
        assert agent.model == "gemini-helium"
        assert agent.output_key == "raw_findings"
        assert len(agent.tools) == 4

    def test_critic_agent_has_escalate_tool(self):
        """Critic has the escalate_research tool and interpolated max_iterations."""
        with (
            _adk_context(),
            patch.object(
                critic_mod, "get_settings", return_value=_mock_settings(max_research_iterations=4)
            ),
        ):
            agent = critic_mod.create_critic_agent()

        assert agent.name == "critic"
        assert agent.output_key == "critique"
        assert len(agent.tools) == 1
        assert "maximum of 4 research iterations" in agent.instruction

    def test_fact_checker_has_search(self):
        """Fact-checker has search tool for verification."""
        with (
            _adk_context(),
            patch.object(fact_checker_mod, "get_settings", return_value=_mock_settings()),
        ):
            agent = fact_checker_mod.create_fact_checker_agent()

        assert agent.name == "fact_checker"
        assert agent.output_key == "fact_check_report"
        assert len(agent.tools) == 1

    def test_writer_agent_no_tools(self):
        """Writer is pure synthesis, no tools."""
        with (
            _adk_context(),
            patch.object(writer_mod, "get_settings", return_value=_mock_settings()),
        ):
            agent = writer_mod.create_writer_agent()

        assert agent.name == "writer"
        assert agent.model == "gemini-4-neon"
        assert agent.output_key == "final_report"
        assert not agent.tools


class TestPipelineAssembly:
    """Tests for the full pipeline structure."""

    def test_pipeline_structure(self):
        """Pipeline has correct workflow structure."""
        mock_s = _mock_settings()

        with (
            _adk_context(),
            patch.object(planner_mod, "get_settings", return_value=mock_s),
            patch.object(researcher_mod, "get_settings", return_value=mock_s),
            patch.object(critic_mod, "get_settings", return_value=mock_s),
            patch.object(fact_checker_mod, "get_settings", return_value=mock_s),
            patch.object(writer_mod, "get_settings", return_value=mock_s),
            patch.object(pipeline_mod, "get_settings", return_value=mock_s),
        ):
            pipeline = pipeline_mod.create_pipeline()

        assert pipeline.name == "research_pipeline"

        edges_str = str(pipeline.edges)
        assert "planner" in edges_str
        assert "researcher" in edges_str
        assert "critic" in edges_str
        assert "fact_checker" in edges_str
        assert "writer" in edges_str

    def test_route_node_emits_event_actions_route(self):
        """route_research yields Event with actions.route for ADK 2.2.0 compatibility."""
        from types import SimpleNamespace

        with (
            _adk_context(),
            patch.object(pipeline_mod, "get_settings", return_value=_mock_settings()),
        ):
            route_node = pipeline_mod._build_route_node()
            fn = getattr(route_node, "_func", route_node)
            ctx = SimpleNamespace(state={})
            events = list(fn(ctx))

        assert len(events) == 1
        assert events[0].actions.route == "continue"

    def test_agents_package_lazily_exports_root_agent(self):
        """src.agents exports root_agent lazily for `adk run src.agents`."""
        import src.agents as agents_pkg

        sentinel = object()
        with patch.object(pipeline_mod, "_cached_root_agent", sentinel):
            assert agents_pkg.root_agent is sentinel
