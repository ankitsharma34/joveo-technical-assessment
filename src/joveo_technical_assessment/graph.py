from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from joveo_technical_assessment.nodes.intake import (
    clarify_node,
    intake_node,
    refine_request_node,
)
from joveo_technical_assessment.state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Conditional Edge 1: Pause for clarification if ambiguous, else proceed to search."""
    if not state.get("is_clear", False):
        return "clarify"
    return "plan_search"


def plan_search_placeholder_node(state: ScoutState) -> dict:
    """Temporary terminal node for Day 1 verification (replaced by Step 5 search loop)."""
    return {
        "run_notes": [
            f"Ready to plan search for '{state.get('role')}' in '{state.get('location')}'."
        ]
    }


def build_graph(checkpointer=None):
    """Construct and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    # Nodes
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("refine_request", refine_request_node)
    builder.add_node("plan_search", plan_search_placeholder_node)

    # Edges
    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {
            "clarify": "clarify",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("clarify", "refine_request")
    builder.add_edge("refine_request", "plan_search")
    builder.add_edge("plan_search", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)