import json
import logging
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from tenacity import retry, stop_after_attempt, wait_exponential

from joveo_technical_assessment.llm import get_llm
from joveo_technical_assessment.renderer import brief_to_markdown
from joveo_technical_assessment.schemas import (
    HiringOutlook,
    MarketBrief,
    MarketInsight,
    RoleRecommendations,
    RunNotes,
)
from joveo_technical_assessment.state import ScoutState

logger = logging.getLogger(__name__)

BRIEF_SYSTEM_PROMPT = """You are a senior talent market strategist at Joveo preparing a client-ready Talent Market Brief for a Customer Success Manager.
Synthesize ONLY the verified metrics provided—never invent numbers, employers, or salary figures.

Strict Rules:
1. `summary`: 2-3 crisp sentences summarizing demand, pay transparency/range, and core skills for the role and location.
2. `insights`: 3 to 5 specific findings covering demand/recency, top hiring employers, compensation, and top skills.
  - Set `evidence_count` to the exact integer number of postings behind each insight.
  - Apply these exact `confidence` thresholds:
    - "High": evidence_count >= 30 AND the underlying metric has strong coverage (e.g., >= 40% salary disclosure for pay claims, or clear skill frequency).
    - "Medium": evidence_count is between 10 and 29, OR evidence_count >= 30 with partial/low salary disclosure (< 40%).
    - "Low": evidence_count < 10, OR 0 postings disclosed salary for a pay insight.
  - Explain the threshold and data coverage in `rationale`.
3. `recommendations`:
  - `suggested_title`: Market-aligned title based on observed postings.
  - `salary_band`: Recommended annual band in the target currency (e.g., "INR 1,200,000 – 1,800,000 / year" using P25–P75), or state clearly if disclosure is insufficient.
  - `top_skills`: Top 5–7 canonical skills from `skill_summary`.
4. `hiring_outlook`: Choose exactly ONE of "Favourable", "Competitive", or "Hard to fill" with a single-line `reason`.
5. `run_notes`: Include `postings_analyzed`, `retries_used`, any `clarifying_qa`, and transparent `assumptions_and_caveats`."""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    reraise=True,
)
def _invoke_brief_with_retry(prompt: str) -> MarketBrief:
    llm = get_llm().with_structured_output(MarketBrief)
    return llm.invoke(
        [
            SystemMessage(content=BRIEF_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
    )


def _enforce_confidence_thresholds(brief: MarketBrief) -> MarketBrief:
    """Deterministically clamp confidence tags and keep rationale aligned."""
    for insight in brief.insights:
        expected: Literal["High", "Medium", "Low"]
        if insight.evidence_count < 10:
            expected = "Low"
        elif insight.evidence_count < 30:
            expected = "Medium"
        else:
            expected = "High" if insight.confidence == "High" else "Medium"

        if insight.confidence != expected:
            insight.confidence = expected
            insight.rationale = (
                f"Assigned {expected} confidence per threshold rules "
                f"(evidence_count={insight.evidence_count})."
            )
    return brief


def _build_fallback_brief(
    state: ScoutState, error_reason: str, clarifying_qa: list[str]
) -> MarketBrief:
    """Deterministic fallback brief if LLM structured output fails after retries."""
    role = state.get("role") or "Target Role"
    location = state.get("location") or "Target Location"
    demand = state.get("demand_stats") or {}
    comp = state.get("compensation_stats") or {}
    skills = state.get("skill_summary") or []
    total = demand.get("total_deduped_postings", 0)
    conf: Literal["High", "Medium", "Low"] = (
        "High" if total >= 30 else ("Medium" if total >= 10 else "Low")
    )

    salary_band = (
        f"{comp.get('currency', 'USD')} {int(comp['p25']):,} – {int(comp['p75']):,} / year"
        if comp.get("p25") and comp.get("p75")
        else f"Insufficient salary disclosure (0/{total} postings)"
    )
    top_skill_names = [s["skill"] for s in skills[:6]] or ["Domain fundamentals"]

    return MarketBrief(
        role=role,
        location=location,
        summary=(
            f"Analyzed {total} deduplicated job postings for {role} in {location}. "
            f"Salary data was disclosed in {comp.get('disclosed_count', 0)} of {total} postings."
        ),
        insights=[
            MarketInsight(
                claim=f"{total} unique postings found ({demand.get('posted_last_7_days', 0)} in last 7 days).",
                confidence=conf,
                evidence_count=total,
                rationale=f"Based on {total} deduplicated postings.",
            ),
            MarketInsight(
                claim=f"Observed middle-50% annual pay band: {salary_band}.",
                confidence="Low" if comp.get("disclosed_count", 0) < 10 else conf,
                evidence_count=comp.get("disclosed_count", 0),
                rationale=f"Salary disclosed in {comp.get('disclosed_count', 0)}/{total} postings.",
            ),
        ],
        recommendations=RoleRecommendations(
            suggested_title=role,
            salary_band=salary_band,
            top_skills=top_skill_names,
        ),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="Active market demand requires competitive compensation and clear skill positioning.",
        ),
        run_notes=RunNotes(
            clarifying_qa=clarifying_qa,
            postings_analyzed=total,
            retries_used=state.get("retry_count", 0),
            assumptions_and_caveats=[f"Fallback brief generated due to LLM output error: {error_reason}"],
        ),
    )


def generate_brief_node(state: ScoutState) -> dict:
    """Step 5: Produce validated Pydantic MarketBrief and synchronized Markdown output."""
    postings = state.get("deduped_postings") or []
    demand = state.get("demand_stats") or {}
    comp = state.get("compensation_stats") or {}
    skills = state.get("skill_summary") or []
    retries = state.get("retry_count", 0)
    prior_notes = state.get("run_notes") or []
    clarifying_qa = [n for n in prior_notes if n.startswith("Questions:")]

    payload = {
        "role": state.get("role"),
        "location": state.get("location"),
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "target_currency": state.get("target_currency"),
        "demand_stats": demand,
        "compensation_stats": comp,
        "top_skills": skills,
        "postings_analyzed": len(postings),
        "retries_used": retries,
        "clarifying_qa": clarifying_qa,
        "prior_run_notes": prior_notes,
    }

    try:
        brief = _invoke_brief_with_retry(json.dumps(payload, indent=2))
        brief = _enforce_confidence_thresholds(brief)
        brief.run_notes.postings_analyzed = len(postings)
        brief.run_notes.retries_used = retries
        brief.run_notes.clarifying_qa = clarifying_qa
    except Exception as exc:
        logger.warning("Structured brief generation failed after retries; using fallback: %s", exc)
        brief = _build_fallback_brief(state, type(exc).__name__, clarifying_qa)

    markdown_output = brief_to_markdown(brief)

    return {
        "market_brief": brief,
        "brief_markdown": markdown_output,
        "run_notes": ["Generated validated MarketBrief JSON and synchronized Markdown report."],
    }