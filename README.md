# Talent Market Scout Agent

A LangGraph agent that turns a hiring request into an evidence-backed talent market brief for a Customer Success Manager. Given a role and location, it checks whether the request needs clarification, queries live job postings via the Adzuna API, computes pay and demand figures in Python, extracts skills across batches, and outputs both JSON and Markdown briefs.

## Graph Flow

```mermaid
flowchart TD
    START([START]) --> intake[intake_node]
    intake -->|is_clear = False| clarify[clarify_node<br/>interrupt]
    intake -->|is_clear = True| plan_search[plan_search_node]
    clarify -->|Command resume| refine_request[refine_request_node]
    refine_request --> plan_search
    plan_search --> fetch_postings["fetch_postings_node<br/>@tool search_jobs"]
    fetch_postings -->|< 10 postings & retries < 2| broaden_search[broaden_search_node]
    broaden_search --> fetch_postings
    fetch_postings -->|>= 10 postings or retries == 2| compute_stats[compute_stats_node]
    compute_stats -->|Send API batches| extract_batch_skills[extract_batch_skills_node]
    extract_batch_skills --> reduce_analysis[reduce_analysis_node]
    reduce_analysis --> generate_brief[generate_brief_node]
    generate_brief --> END([END])

```

## Project Layout

```text
src/joveo_technical_assessment/
├── config.py          # pydantic-settings configuration loaded from .env
├── llm.py             # Provider factory (Gemini, OpenAI, Anthropic)
├── schemas.py         # Pydantic models for intake, search plans, batches, and MarketBrief
├── state.py           # TypedDict ScoutState with custom deduplicating reducer
├── analysis.py        # Deterministic pay percentiles, recency stats, and skill canonicalization
├── renderer.py        # Deterministic MarketBrief -> Markdown formatter
├── cli.py             # Rich terminal runner handling interrupt() and Command(resume=...)
├── tools/
│   └── adzuna.py      # @tool search_jobs with tenacity backoff and cross-board deduplication
└── nodes/
    ├── intake.py      # Ambiguity check, interrupt() pause, and answer merging
    ├── search.py      # Search planner, tool-calling fetch, and 2x broadening loop
    ├── analyze.py     # Deterministic stats + LangGraph Send API Map-Reduce skill extraction
    └── brief.py       # Structured MarketBrief generation with retries and fallback
scripts/
└── generate_samples.py # Reproduces samples/clear_run and samples/ambiguous_run
samples/
├── clear_run/         # "Senior Data Analyst, Bangalore" (no pause)
└── ambiguous_run/     # "Engineer, Texas" (pauses, asks 2 questions, resumes)

```

## Setup

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

1. Clone the repository and install dependencies:

```bash
git clone <your-repo-url>
cd joveo-technical-assessment
uv sync
```

1. Create `.env` from `.env.example` and add your API keys:

```bash
cp .env.example .env
```

Required variables:

* `LLM_PROVIDER`: `gemini` (default), `openai`, or `anthropic`
* `LLM_MODEL`: e.g. `gemini-3.5-flash-lite`
* `GEMINI_API_KEY` (or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`)
* `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` from [developer.adzuna.com](https://developer.adzuna.com/)

## How to Run

Run a query from the CLI:

```bash
uv run scout "Senior Data Analyst, Bangalore"
```

When given an ambiguous prompt, the CLI pauses at Step 2 and asks for answers in the terminal:

```bash
uv run scout "Engineer, Texas"
```

Optionally export the brief artifacts (`request.txt`, `brief.json`, `brief.md`, and clarifying logs) to a folder:

```bash
uv run scout "Senior Data Analyst, Bangalore" --out-dir ./output
```

Regenerate the two committed sample runs in `samples/`:

```bash
uv run python scripts/generate_samples.py
```

## Confidence Tag Thresholds

Every insight in the brief carries a confidence tag enforced in `nodes/brief.py`:

* **High**: 30 or more deduplicated postings support the finding, with strong coverage on the underlying metric (at least 40% salary disclosure for pay claims).
* **Medium**: 10 to 29 postings support the finding, or 30+ postings with partial salary disclosure (< 40%).
* **Low**: Fewer than 10 postings support the finding, or 0 postings disclosed pay.

## Known Limitations

* Adzuna search results truncate long job descriptions to short snippets, so niche tools buried near the bottom of a posting can be missed during skill extraction.
* Salary disclosure varies sharply by region (for example, 7.4% in the Bangalore sample vs. 100% in the Austin sample). Pay bands from low-disclosure markets are directional only.
* Hourly vs. annual pay normalization uses currency-specific numeric heuristics rather than parsing text units like `/hr` or `LPA` from description prose.
