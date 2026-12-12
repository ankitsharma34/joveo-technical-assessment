from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from joveo_technical_assessment.analysis import (
    canonicalize_skill,
    compute_compensation_stats,
    compute_demand_stats,
    merge_batch_skills,
)
from joveo_technical_assessment.config import settings
from joveo_technical_assessment.llm import get_llm
from joveo_technical_assessment.schemas import BatchMetrics, JobPosting
from joveo_technical_assessment.state import ScoutState


class BatchWorkerInput(TypedDict):
    """Isolated payload passed to each parallel Send worker."""

    batch_index: int
    postings: list[JobPosting]


def compute_stats_node(state: ScoutState) -> dict:
    """Deterministic Python calculation of demand/volume and compensation metrics."""
    postings = state.get("deduped_postings") or []
    target_currency = state.get("target_currency", "USD")
    retries = state.get("retry_count", 0)

    comp_stats = compute_compensation_stats(postings, target_currency)
    demand_stats = compute_demand_stats(postings)

    notes = [
        f"Computed deterministic metrics on {len(postings)} postings "
        f"(salary disclosed in {comp_stats['disclosed_count']}/{len(postings)})."
    ]
    if len(postings) < settings.min_postings_threshold:
        notes.append(
            f"Thin evidence caveat: only {len(postings)} postings found after {retries} broadening retries."
        )

    return {
        "compensation_stats": comp_stats,
        "demand_stats": demand_stats,
        "run_notes": notes,
    }


def fan_out_skill_batches(state: ScoutState) -> list[Send] | str:
    """Map step: chunk postings into batches of `settings.batch_size` and fan out via Send."""
    postings = state.get("deduped_postings") or []
    if not postings:
        return "reduce_analysis"

    batch_size = max(10, settings.batch_size)
    chunks = [postings[i : i + batch_size] for i in range(0, len(postings), batch_size)]

    return [
        Send(
            "extract_batch_skills",
            {"batch_index": idx, "postings": chunk},
        )
        for idx, chunk in enumerate(chunks)
    ]


BATCH_SKILL_PROMPT = """You are a technical talent analyst extracting required skills from job postings.
For the given batch of job postings:
1. Identify concrete technical skills, tools, frameworks, cloud platforms, languages, and domain competencies mentioned in each posting's title and description.
2. Count each skill AT MOST ONCE per posting (document frequency, not raw keyword repetition).
3. Canonicalize spelling variants (e.g., use "PostgreSQL" instead of "Postgres", "Node.js" instead of "NodeJS", "Kubernetes" instead of "k8s", "AWS" instead of "Amazon Web Services").
4. Return `skill_counts` mapping canonical skill name -> number of postings in this batch requiring it."""


def extract_batch_skills_node(batch_state: BatchWorkerInput) -> dict:
    """Parallel Map worker: extract canonicalized skill document frequencies for one batch."""
    batch_idx = batch_state["batch_index"]
    postings = batch_state["postings"]

    formatted_items = []
    for i, p in enumerate(postings, start=1):
        desc_snippet = (p.description or "")[:900].replace("\n", " ")
        formatted_items.append(f"[{i}] Title: {p.title} | Snippet: {desc_snippet}")

    llm = get_llm().with_structured_output(BatchMetrics)
    prompt = (
        f"Batch index: {batch_idx}\n"
        f"Postings count: {len(postings)}\n\n"
        + "\n".join(formatted_items)
    )

    metrics: BatchMetrics = llm.invoke(
        [
            SystemMessage(content=BATCH_SKILL_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    # Normalize keys defensively and clamp counts to batch size
    cleaned_counts: dict[str, int] = {}
    for raw_k, cnt in metrics.skill_counts.items():
        canon = canonicalize_skill(raw_k)
        if canon and cnt > 0:
            cleaned_counts[canon] = min(
                len(postings), cleaned_counts.get(canon, 0) + int(cnt)
            )

    normalized_metrics = BatchMetrics(
        batch_index=batch_idx,
        postings_in_batch=len(postings),
        skill_counts=cleaned_counts,
    )

    return {"batch_analyses": [normalized_metrics]}


def reduce_analysis_node(state: ScoutState) -> dict:
    """Reduce step: merge skill counts from all parallel batches into final rankings."""
    postings = state.get("deduped_postings") or []
    batches = state.get("batch_analyses") or []
    merged_skills = merge_batch_skills(batches, total_postings=len(postings))

    return {
        "skill_summary": merged_skills,
        "run_notes": [
            f"Merged skill frequencies across {len(batches)} parallel batch(es); "
            f"identified {len(merged_skills)} top canonical skills."
        ],
    }