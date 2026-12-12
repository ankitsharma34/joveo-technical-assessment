from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from joveo_technical_assessment.config import settings
from joveo_technical_assessment.nodes.intake import (
    clarify_node,
    intake_node,
    refine_request_node,
)
from joveo_technical_assessment.nodes.search import (
    broaden_search_node,
    check_posting_volume,
    fetch_postings_node,
    plan_search_node,
)
from joveo_technical_assessment.state import ScoutState


def route_after_intake(state: ScoutState) -> Literal["clarify", "plan_search"]:
    """Conditional Edge 1: Pause for clarification if ambiguous, else proceed to search."""
    if not state.get("is_clear", False):
        return "clarify"
    return "plan_search"


def analyze_market_placeholder_node(state: ScoutState) -> dict:
    """Temporary terminal node for Step 5 verification (replaced by Step 6 analysis)."""
    postings = state.get("deduped_postings") or []
    retries = state.get("retry_count", 0)
    notes = []
    if len(postings) < settings.min_postings_threshold:
        notes.append(
            f"Proceeding with thin evidence ({len(postings)} postings) after {retries} search retries."
        )
    notes.append(f"Ready to analyze {len(postings)} deduplicated postings.")
    return {"run_notes": notes}


def build_graph(checkpointer=None):
    """Construct and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    # Nodes
    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("refine_request", refine_request_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyze_market", analyze_market_placeholder_node)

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
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        check_posting_volume,
        {
            "broaden_search": "broaden_search",
            "analyze_market": "analyze_market",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyze_market", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)