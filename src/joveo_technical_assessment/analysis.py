from collections import Counter
from datetime import datetime, timezone
import math
from typing import Any

from joveo_technical_assessment.schemas import BatchMetrics, JobPosting

# Approximate FX conversion rates to USD for cross-currency normalization
FX_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 0.0118,
    "GBP": 1.27,
    "EUR": 1.08,
    "CAD": 0.72,
    "AUD": 0.65,
    "SGD": 0.74,
}

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "pg": "PostgreSQL",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "py": "Python",
    "python3": "Python",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "amazon web services": "AWS",
    "aws": "AWS",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "gcp": "GCP",
    "microsoft azure": "Azure",
    "azure": "Azure",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
}


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize common skill spelling variants into a canonical label."""
    cleaned = raw_skill.strip()
    if not cleaned:
        return ""
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def _convert_currency(amount: float, from_curr: str, to_curr: str) -> tuple[float, bool]:
    """Convert amount between currencies. Returns (converted_amount, is_exact_or_known)."""
    src = from_curr.upper().strip()
    dst = to_curr.upper().strip()
    if src == dst:
        return amount, True
    if src in FX_TO_USD and dst in FX_TO_USD:
        usd_val = amount * FX_TO_USD[src]
        return usd_val / FX_TO_USD[dst], True
    return amount, False


def _normalize_to_annual(val: float, currency: str) -> tuple[float, str | None]:
    """Detect obvious hourly/monthly figures and annualize them."""
    curr = currency.upper()
    # Heuristic thresholds for USD/GBP/EUR/CAD/AUD/SGD vs INR
    if curr == "INR":
        if val < 5_000:
            return val * 2080, "Annualized suspected hourly INR figure (x2080)"
        if val < 150_000:
            return val * 12, "Annualized suspected monthly INR figure (x12)"
    else:
        if val < 250:
            return val * 2080, f"Annualized suspected hourly {curr} figure (x2080)"
        if val < 15_000:
            return val * 12, f"Annualized suspected monthly {curr} figure (x12)"
    return val, None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolated percentile on a non-empty sorted list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    k = (n - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (k - f) * (sorted_vals[c] - sorted_vals[f])


def compute_compensation_stats(
    postings: list[JobPosting], target_currency: str
) -> dict[str, Any]:
    """Deterministically compute salary distribution and disclosure rate."""
    total = len(postings)
    if total == 0:
        return {
            "total_postings": 0,
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "currency": target_currency.upper(),
            "period": "annual",
            "p25": None,
            "median": None,
            "p75": None,
            "min": None,
            "max": None,
            "notes": ["No postings available to compute compensation."],
        }

    midpoints: list[float] = []
    notes: set[str] = set()

    for p in postings:
        low = p.salary_min_annual
        high = p.salary_max_annual
        if low is None and high is None:
            continue

        raw_mid = (
            (low + high) / 2.0
            if (low is not None and high is not None)
            else float(low if low is not None else high)
        )
        if raw_mid <= 0:
            continue

        annual_val, period_note = _normalize_to_annual(raw_mid, p.currency)
        if period_note:
            notes.add(period_note)

        converted_val, fx_known = _convert_currency(annual_val, p.currency, target_currency)
        if not fx_known:
            notes.add(f"Unrecognized currency '{p.currency}' left unconverted.")
        elif p.currency.upper() != target_currency.upper():
            notes.add(f"Converted {p.currency.upper()} salaries to {target_currency.upper()}.")

        midpoints.append(round(converted_val, 2))

    disclosed = len(midpoints)
    disclosure_rate = round((disclosed / total) * 100.0, 1)

    if disclosed == 0:
        notes.add(f"Insufficient salary disclosure (0/{total} postings listed pay).")
        return {
            "total_postings": total,
            "disclosed_count": 0,
            "disclosure_rate_pct": 0.0,
            "currency": target_currency.upper(),
            "period": "annual",
            "p25": None,
            "median": None,
            "p75": None,
            "min": None,
            "max": None,
            "notes": sorted(notes),
        }

    midpoints.sort()
    return {
        "total_postings": total,
        "disclosed_count": disclosed,
        "disclosure_rate_pct": disclosure_rate,
        "currency": target_currency.upper(),
        "period": "annual",
        "min": round(midpoints[0], 0),
        "p25": round(_percentile(midpoints, 25), 0),
        "median": round(_percentile(midpoints, 50), 0),
        "p75": round(_percentile(midpoints, 75), 0),
        "max": round(midpoints[-1], 0),
        "notes": sorted(notes),
    }


def compute_demand_stats(postings: list[JobPosting]) -> dict[str, Any]:
    """Deterministically compute volume, posting recency, and top hiring employers."""
    total = len(postings)
    now = datetime.now(timezone.utc)
    last_7_days = 0
    last_30_days = 0
    older_or_unknown = 0
    employer_counts: Counter[str] = Counter()

    for p in postings:
        emp = p.company.strip() if p.company else "Unknown Employer"
        if emp.lower() not in {"unknown", "unknown employer", "confidential", ""}:
            employer_counts[emp] += 1

        if not p.created:
            older_or_unknown += 1
            continue

        try:
            dt = datetime.fromisoformat(p.created.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = (now - dt).total_seconds() / 86400.0
            if age_days <= 7:
                last_7_days += 1
                last_30_days += 1
            elif age_days <= 30:
                last_30_days += 1
            else:
                older_or_unknown += 1
        except ValueError:
            older_or_unknown += 1

    return {
        "total_deduped_postings": total,
        "posted_last_7_days": last_7_days,
        "posted_last_30_days": last_30_days,
        "older_or_undated": older_or_unknown,
        "top_employers": [
            {"company": comp, "openings": cnt} for comp, cnt in employer_counts.most_common(5)
        ],
    }


def merge_batch_skills(batches: list[BatchMetrics], total_postings: int) -> list[dict[str, Any]]:
    """Aggregate canonicalized skill frequencies across all Map-Reduce batches."""
    merged: Counter[str] = Counter()
    for batch in batches:
        for raw_skill, count in batch.skill_counts.items():
            canon = canonicalize_skill(raw_skill)
            if canon:
                merged[canon] += count

    top_skills = []
    for skill, count in merged.most_common(15):
        capped_count = min(count, total_postings)
        share_pct = round((capped_count / total_postings) * 100.0, 1) if total_postings > 0 else 0.0
        top_skills.append(
            {
                "skill": skill,
                "posting_count": capped_count,
                "share_pct": share_pct,
            }
        )
    return top_skills