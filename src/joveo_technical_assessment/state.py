import operator
from typing import Annotated, TypedDict

from joveo_technical_assessment.schemas import (
    BatchMetrics,
    JobPosting,
    MarketBrief,
    SearchPlan,
)


def merge_postings(existing: list[JobPosting], new: list[JobPosting]) -> list[JobPosting]:
    """Custom LangGraph reducer that appends new postings while deduplicating by job_id."""
    seen = {p.job_id: p for p in existing}
    for posting in new:
        if posting.job_id not in seen:
            seen[posting.job_id] = posting
    return list(seen.values())


class ScoutState(TypedDict, total=False):
    # --- 1. Inputs & Clarification (Steps 1 & 2) ---
    raw_request: str
    role: str | None
    location: str | None
    country_code: str
    seniority: str | None
    work_mode: str | None
    target_currency: str
    is_clear: bool
    clarifying_questions: list[str]
    clarifying_answers: str | None

    # --- 2. Search & Fetch Loop (Step 3) ---
    search_plan: SearchPlan | None
    retry_count: int
    raw_postings: Annotated[list[JobPosting], merge_postings]
    deduped_postings: list[JobPosting]

    # --- 3. Analysis & Final Output (Steps 4 & 5) ---
    batch_analyses: Annotated[list[BatchMetrics], operator.add]
    compensation_stats: dict
    demand_stats: dict
    skill_summary: list[dict]
    market_brief: MarketBrief | None
    brief_markdown: str | None
    run_notes: Annotated[list[str], operator.add]