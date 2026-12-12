from typing import Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from joveo_technical_assessment.nodes.analyze import (
    compute_stats_node,
    extract_batch_skills_node,
    fan_out_skill_batches,
    reduce_analysis_node,
)
from joveo_technical_assessment.nodes.brief import generate_brief_node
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
    builder.add_node("compute_stats", compute_stats_node)
    builder.add_node("extract_batch_skills", extract_batch_skills_node)
    builder.add_node("reduce_analysis", reduce_analysis_node)
    builder.add_node("generate_brief", generate_brief_node)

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
            "analyze_market": "compute_stats",
        },
    )
    builder.add_edge("broaden_search", "fetch_postings")

    # Map-Reduce Analysis via LangGraph Send API -> Brief Generation
    builder.add_conditional_edges(
        "compute_stats",
        fan_out_skill_batches,
        ["extract_batch_skills", "reduce_analysis"],
    )
    builder.add_edge("extract_batch_skills", "reduce_analysis")
    builder.add_edge("reduce_analysis", "generate_brief")
    builder.add_edge("generate_brief", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(checkpointer=memory)