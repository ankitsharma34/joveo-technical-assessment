import json
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from joveo_technical_assessment.config import settings
from joveo_technical_assessment.llm import get_llm
from joveo_technical_assessment.schemas import JobPosting, SearchPlan
from joveo_technical_assessment.state import ScoutState
from joveo_technical_assessment.tools.adzuna import (
    normalize_and_dedupe_postings,
    search_jobs,
)

PLAN_SYSTEM_PROMPT = """You are a recruitment search strategist.
Given a normalized job role, location, and optional seniority/work-mode constraints, produce a concise SearchPlan for the Adzuna Jobs API.
- Include 2 to 3 realistic `title_variants` (e.g., ["Senior Data Analyst", "Data Analyst", "Business Intelligence Analyst"]).
- Keep `location` clean (e.g., "Bangalore", "Austin, Texas", or "United States").
- Set `max_days_old` to 30 and `target_postings` to 50."""


def plan_search_node(state: ScoutState) -> dict:
    """Draft an initial structured search plan from finalized intake parameters."""
    llm = get_llm().with_structured_output(SearchPlan)
    prompt = (
        f"Role: {state.get('role')}\n"
        f"Location: {state.get('location')}\n"
        f"Country Code: {state.get('country_code', 'in')}\n"
        f"Seniority: {state.get('seniority') or 'Any'}\n"
        f"Work Mode: {state.get('work_mode') or 'Any'}"
    )
    plan: SearchPlan = llm.invoke(
        [
            SystemMessage(content=PLAN_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )
    # Enforce the country_code resolved during intake
    plan.country_code = state.get("country_code", plan.country_code).lower()

    return {
        "search_plan": plan,
        "run_notes": [
            f"Search plan created: titles={plan.title_variants}, where='{plan.location}', "
            f"country='{plan.country_code}', max_days_old={plan.max_days_old}."
        ],
    }


FETCH_SYSTEM_PROMPT = """You are a job market data collector with access to the `search_jobs` tool.
Call `search_jobs` for the planned `title_variants` in the target `location` and `country` to gather real postings.
- Issue one tool call per title variant (up to 3 calls) with `results_per_page=50` and `page=1`.
- Pass the exact `country` code and `max_days_old` specified in the plan."""


def fetch_postings_node(state: ScoutState) -> dict:
    """Use LLM tool calling to execute `search_jobs` and deduplicate fetched postings."""
    plan = state["search_plan"]
    llm_with_tools = get_llm().bind_tools([search_jobs])

    plan_summary = (
        f"Title variants: {plan.title_variants}\n"
        f"Location: {plan.location}\n"
        f"Country: {plan.country_code}\n"
        f"Max days old: {plan.max_days_old}\n"
        f"Target postings: {plan.target_postings}"
    )

    ai_msg = llm_with_tools.invoke(
        [
            SystemMessage(content=FETCH_SYSTEM_PROMPT),
            HumanMessage(content=plan_summary),
        ]
    )

    tool_calls = getattr(ai_msg, "tool_calls", None) or []
    raw_items: list[dict] = []
    api_errors: list[str] = []

    # Fallback: if the model didn't emit a tool call, invoke search_jobs directly for primary title
    if not tool_calls:
        tool_calls = [
            {
                "name": "search_jobs",
                "args": {
                    "what": plan.title_variants[0],
                    "where": plan.location,
                    "country": plan.country_code,
                    "results_per_page": 50,
                    "page": 1,
                    "max_days_old": plan.max_days_old,
                },
                "id": "fallback-call-1",
            }
        ]

    for call in tool_calls:
        if call["name"] != "search_jobs":
            continue
        args = dict(call["args"])
        args["country"] = plan.country_code
        result = search_jobs.invoke(args)
        if result.get("error"):
            api_errors.append(result["error"])
        raw_items.extend(result.get("postings", []))

    new_deduped: list[JobPosting] = normalize_and_dedupe_postings(raw_items)

    # Compute combined deduplicated list across any prior retry attempts
    existing = state.get("raw_postings") or []
    combined_map = {p.job_id: p for p in existing}
    for p in new_deduped:
        if p.job_id not in combined_map:
            combined_map[p.job_id] = p
    all_deduped = list(combined_map.values())

    attempt_num = state.get("retry_count", 0) + 1
    note = (
        f"Fetch attempt #{attempt_num}: retrieved {len(new_deduped)} unique postings "
        f"(total cumulative unique: {len(all_deduped)})."
    )
    if api_errors:
        note += f" API warnings: {list(set(api_errors))}."

    return {
        "raw_postings": new_deduped,
        "deduped_postings": all_deduped,
        "run_notes": [note],
    }


BROADEN_SYSTEM_PROMPT = """You are a recruitment search strategist broadening a search that returned too few postings.
Modify the previous SearchPlan to capture more relevant candidates:
- Simplify overly specific titles (drop seniority prefixes like "Principal" or "Staff" or niche stack modifiers) and add broader adjacent titles.
- Increase `max_days_old` (e.g., from 30 to 60 or 90).
- If `retry_number == 2` and the location is a specific city (e.g., "Jaipur" or "Austin, Texas"), broaden `location` to the state or country name so regional/remote openings are captured."""


def broaden_search_node(state: ScoutState) -> dict:
    """Broaden title variants, date window, or geography when postings are below threshold."""
    next_retry = state.get("retry_count", 0) + 1
    prev_plan = state["search_plan"]

    llm = get_llm().with_structured_output(SearchPlan)
    prompt = (
        f"Retry number: {next_retry} of {settings.max_search_retries}\n"
        f"Postings found so far: {len(state.get('deduped_postings') or [])} "
        f"(minimum required: {settings.min_postings_threshold})\n"
        f"Previous plan: {json.dumps(prev_plan.model_dump())}"
    )
    broadened: SearchPlan = llm.invoke(
        [
            SystemMessage(content=BROADEN_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )
    broadened.country_code = prev_plan.country_code

    return {
        "search_plan": broadened,
        "retry_count": next_retry,
        "run_notes": [
            f"Too few postings (<{settings.min_postings_threshold}). Broadening search (retry {next_retry}/{settings.max_search_retries}): "
            f"titles={broadened.title_variants}, where='{broadened.location}', max_days_old={broadened.max_days_old}."
        ],
    }


def check_posting_volume(state: ScoutState) -> Literal["broaden_search", "analyze_market"]:
    """Conditional Edge 2: Retry up to max_search_retries if posting count is too low."""
    count = len(state.get("deduped_postings") or [])
    retries = state.get("retry_count", 0)

    if count < settings.min_postings_threshold and retries < settings.max_search_retries:
        return "broaden_search"
    return "analyze_market"