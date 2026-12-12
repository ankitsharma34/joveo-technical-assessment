from typing import Literal
from pydantic import BaseModel, Field


class IntakeAssessment(BaseModel):
    """Structured output for Step 1 & Step 2 ambiguity detection."""

    role: str = Field(..., description="Normalized job title or role requested.")
    location: str = Field(..., description="City, state, or country requested.")
    country_code: str = Field(
        default="in",
        description="2-letter ISO country code for Adzuna API (e.g., 'in', 'us', 'gb').",
    )
    seniority: str | None = Field(
        default=None, description="Optional seniority level (e.g., Junior, Senior, Lead)."
    )
    work_mode: Literal["remote", "hybrid", "onsite"] | None = Field(
        default=None, description="Optional work arrangement."
    )
    target_currency: str = Field(
        default="INR",
        description="3-letter ISO currency code matching the target country (e.g., INR, USD, GBP).",
    )
    is_clear: bool = Field(
        ...,
        description="True if role and location are specific enough to search; False if ambiguous.",
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty if True.",
    )


class SearchPlan(BaseModel):
    """Structured query plan used by the tool-calling search node."""

    title_variants: list[str] = Field(
        ..., min_length=1, max_length=4, description="Primary title plus close variants."
    )
    location: str = Field(..., description="Target location query string.")
    country_code: str = Field(..., description="2-letter Adzuna country code.")
    max_days_old: int = Field(default=30, description="Lookback window in days.")
    target_postings: int = Field(default=50, description="Desired minimum sample size.")


class JobPosting(BaseModel):
    """Normalized representation of a single job posting from Adzuna."""

    job_id: str
    title: str
    company: str
    location: str
    description: str
    created: str | None = None
    salary_min_annual: float | None = None
    salary_max_annual: float | None = None
    currency: str = "USD"
    redirect_url: str | None = None


class BatchMetrics(BaseModel):
    """Extracted skill frequencies from one batch of postings."""

    batch_index: int
    postings_in_batch: int
    skill_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Canonical skill -> number of postings in this batch mentioning it once.",
    )


class MarketInsight(BaseModel):
    """Evidence-backed market finding with explicit confidence tag."""

    claim: str = Field(..., description="Specific, data-backed finding.")
    confidence: Literal["High", "Medium", "Low"]
    evidence_count: int = Field(..., ge=0, description="Number of postings supporting this claim.")
    rationale: str = Field(..., description="Why this confidence tag applies based on sample size.")


class RoleRecommendations(BaseModel):
    """Actionable hiring guidance for a Customer Success Manager."""

    suggested_title: str
    salary_band: str = Field(..., description="Recommended pay band in target currency/period.")
    top_skills: list[str] = Field(..., min_length=1, max_length=8)


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(..., description="Concise one-line justification.")


class RunNotes(BaseModel):
    """Audit trail of clarifications, sample size, and assumptions."""

    clarifying_qa: list[str] = Field(default_factory=list)
    postings_analyzed: int
    retries_used: int
    assumptions_and_caveats: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured brief rendered to both JSON and Markdown."""

    role: str
    location: str
    summary: str = Field(..., description="2-3 sentences summarizing the market.")
    insights: list[MarketInsight] = Field(..., min_length=2)
    recommendations: RoleRecommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes