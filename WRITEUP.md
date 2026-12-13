# Talent Market Scout Agent — Design Notes

## Architecture

I built the agent as an explicit `StateGraph` (`src/joveo_technical_assessment/graph.py`) backed by a `TypedDict` state (`ScoutState`) and Pydantic schemas (`schemas.py`). Rather than letting an LLM run an open-ended ReAct loop across the entire task, I separated deterministic computation from model judgment:

1. **Typed State & Reducers (`state.py`)**: `raw_postings` uses a custom `merge_postings` reducer keyed on Adzuna `job_id` plus a normalized `(title, company, location)` tuple. When the search loop retries with broader titles, new results merge into state without duplicate counting. `batch_analyses` uses `operator.add` so parallel map workers append cleanly.
2. **Tool Calling & Bounded Retry Loop (`nodes/search.py`, `tools/adzuna.py`)**: `search_jobs` is exposed as a LangChain `@tool` bound to the model (`llm.bind_tools([search_jobs])`). The model emits search calls for planned title variants, wrapped in `tenacity` exponential backoff for HTTP `429` and `5xx` responses. Conditional edge `check_posting_volume` checks whether deduplicated volume reaches `MIN_POSTINGS_THRESHOLD` (10). If not, `broaden_search_node` widens the date window and relaxes titles or city filters up to twice (`MAX_SEARCH_RETRIES = 2`) before moving on with a low-evidence caveat.
3. **Deterministic Math + Map-Reduce Skill Extraction (`analysis.py`, `nodes/analyze.py`)**: LLMs frequently miscalculate medians and percentiles over raw lists. `compute_stats_node` computes P25, median, P75, disclosure rate, posting recency, and top employers directly in Python. To stay within context limits on large searches (>200 postings), `fan_out_skill_batches` splits postings into chunks of 50 and fans them out in parallel via LangGraph's `Send` API. Each worker extracts canonicalized skills once per posting, and `reduce_analysis_node` merges document frequencies.
4. **Structured Output & Guardrails (`nodes/brief.py`, `renderer.py`)**: `generate_brief_node` uses `.with_structured_output(MarketBrief)` with a 3-attempt retry wrapper and a deterministic fallback builder so malformed responses never break a run. A post-processor clamps confidence tags against hard thresholds (`<10` Low, `10–29` Medium, `>=30` High) before `brief_to_markdown` renders the Markdown file from the exact same Pydantic object.

## Human-in-the-Loop

Ambiguity handling sits between `intake` and `plan_search`. `intake_node` evaluates whether both role discipline and target geography are specific enough to search. On a clear request like `"Senior Data Analyst, Bangalore"`, `route_after_intake` skips clarification and enters `plan_search`.

On an underspecified request like `"Engineer, Texas"`, `route_after_intake` routes to `clarify_node`, which calls LangGraph's `interrupt({"type": "clarification_needed", "questions": ...})`. Because the graph is compiled with `MemorySaver` and invoked with a `thread_id`, LangGraph checkpoints the state and suspends execution. When the caller supplies answers via `Command(resume=user_answers)`, LangGraph re-enters `clarify_node`, receives the user's text as the return value of `interrupt()`, logs the Q&A pair to `run_notes`, and routes to `refine_request_node` to lock in finalized parameters. Even if the user replies vaguely, `refine_request_node` commits to a standard interpretation and sets `is_clear = True` so the graph cannot enter an infinite clarification loop.

## Failure Modes

- **Truncated descriptions from Adzuna**: The search endpoint returns description excerpts rather than full job posts. Skills listed only in the bottom third of a long JD are undercounted.
- **Regional pay disclosure skew**: In our Bangalore Data Analyst run, only 5 of 68 postings (7.4%) included structured salary fields, making the P25–P75 band sensitive to outliers. In contrast, our Austin Backend Engineer run had 100% disclosure (52/52), though some Adzuna US figures include platform-estimated ranges rather than employer-stated bands.
- **Keyword-based search misses adjacent titles**: Searching `"Data Analyst"` variants can miss roles titled `"Product Analyst"` or `"Decision Scientist"` unless explicitly included in `title_variants`.
- **Period/currency heuristics**: `_normalize_to_annual` infers hourly vs. monthly vs. annual figures from numeric magnitude thresholds (`<250` hourly, `<15,000` monthly for USD), which can misclassify part-time contracts or stipends.

## What's Next

- **Cross-session memory with LangGraph `Store`**: Persist user defaults (preferred currency, target countries, standard seniority filters) across separate threads so repeat CSM workflows need fewer clarifications.
- **Full JD enrichment & multi-source aggregation**: Follow `redirect_url` where permitted or combine Adzuna with Greenhouse/Lever public board APIs to extract skills from complete descriptions and separate employer-stated pay from board estimates.
- **Search plan approval pause**: Add an optional second `interrupt()` before `fetch_postings` in a minimal web UI so a CSM can edit title variants or exclude noisy keywords before API calls run.
