"""Pipeline assembly – graph-based Workflow orchestration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from src.agents.critic import create_critic_agent
from src.agents.fact_checker import create_fact_checker_agent
from src.agents.planner import create_planner_agent
from src.agents.researcher import create_researcher_agent
from src.agents.writer import create_writer_agent
from src.config import get_settings

if TYPE_CHECKING:
    from google.adk import Workflow
else:
    Workflow = Any


class StateLike(Protocol):
    """Minimal mutable mapping interface satisfied by dicts and ADK State."""

    def get(self, key: str, default: Any = None) -> Any: ...
    def __setitem__(self, key: str, value: Any) -> None: ...


def decide_research_route(
    state: StateLike,
    max_iterations: int | None = None,
) -> str:
    """Decide whether to continue the Researcher->Critic loop or proceed to Fact-Checker.

    Fixes the off-by-one iteration bug so ``max_iterations`` caps the total number
    of Researcher passes (e.g., ``max_iterations=3`` allows at most 3 passes).
    """
    configured = (
        max_iterations if max_iterations is not None else get_settings().max_research_iterations
    )
    limit = max(1, configured)
    completed_passes = int(state.get("research_iteration", 0)) + 1
    state["research_iteration"] = completed_passes
    is_escalated = bool(state.get("escalation_reason"))

    if is_escalated or completed_passes >= limit:
        return "complete"
    return "continue"


def _build_route_node() -> Any:
    """Build the ADK workflow routing node lazily."""
    from google.adk.events import Event
    from google.adk.events.event_actions import EventActions
    from google.adk.workflow import node

    @node
    def route_research(ctx: Any) -> Any:
        """Routes execution based on research adequacy and iteration count."""
        route = decide_research_route(ctx.state)
        yield Event(actions=EventActions(route=route))

    return route_research


def create_pipeline() -> Workflow:
    """Assemble the full research pipeline.

    Pipeline flow:
        Planner -> Researcher -> Critic -> route_research (loop or proceed)
        -> Fact-Checker -> Writer
    """
    from google.adk import Workflow as AdkWorkflow

    planner = create_planner_agent()
    researcher = create_researcher_agent()
    critic = create_critic_agent()
    fact_checker = create_fact_checker_agent()
    writer = create_writer_agent()
    route_research = _build_route_node()

    # Define the graph-based workflow replacing SequentialAgent and LoopAgent
    pipeline = AdkWorkflow(
        name="research_pipeline",
        description="Multi-agent research pipeline that produces comprehensive, cited reports.",
        edges=[
            ("START", planner, researcher, critic, route_research),
            (route_research, {"continue": researcher, "complete": fact_checker}),
            (fact_checker, writer),
        ],
    )

    return pipeline


_cached_root_agent: Workflow | None = None


def __getattr__(name: str) -> Any:
    """Lazily expose ``root_agent`` for ADK CLI compatibility (`adk run`, `adk web`)."""
    global _cached_root_agent
    if name == "root_agent":
        if _cached_root_agent is None:
            _cached_root_agent = create_pipeline()
        return _cached_root_agent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
