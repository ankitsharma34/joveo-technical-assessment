import logging
from typing import Any

import httpx
from langchain_core.tools import tool
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from joveo_technical_assessment.config import settings
from joveo_technical_assessment.schemas import JobPosting

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

COUNTRY_CURRENCY_MAP = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "nl": "EUR",
    "sg": "SGD",
}


def _is_retryable_http_error(exc: BaseException) -> bool:
    """Retry on network timeouts, HTTP 429 (rate limit), or HTTP 5xx server errors."""
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


@retry(
    retry=retry_if_exception(_is_retryable_http_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def _fetch_adzuna_page(url: str, params: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(timeout=15.0) as client:
        response = client.get(url, params=params)
        response.raise_for_status()
        return response.json()


@tool
def search_jobs(
    what: str,
    where: str,
    country: str = "in",
    results_per_page: int = 50,
    page: int = 1,
    max_days_old: int = 30,
) -> dict[str, Any]:
    """Search live job postings via the Adzuna Jobs API.

    Args:
        what: Job title or keywords (e.g., "Data Analyst", "Backend Engineer").
        where: City, state, or region (e.g., "Bangalore", "Austin, Texas").
        country: 2-letter lowercase ISO country code (e.g., "in", "us", "gb").
        results_per_page: Number of postings to fetch per call (1 to 50).
        page: 1-based result page index.
        max_days_old: Only return postings published within this many days.

    Returns:
        A dictionary containing `total_available`, `postings` list, and optional `error`.
    """
    country_clean = country.lower().strip()
    url = f"{ADZUNA_BASE_URL}/{country_clean}/search/{max(1, page)}"
    params = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "what": what,
        "where": where,
        "results_per_page": min(max(1, results_per_page), 50),
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }

    try:
        payload = _fetch_adzuna_page(url, params)
    except httpx.HTTPStatusError as exc:
        logger.warning("Adzuna HTTP error %s for query '%s' in '%s'", exc.response.status_code, what, where)
        return {
            "total_available": 0,
            "postings": [],
            "error": f"Adzuna API returned HTTP {exc.response.status_code}",
        }
    except Exception as exc:
        logger.warning("Adzuna request failed: %s", exc)
        return {
            "total_available": 0,
            "postings": [],
            "error": f"Adzuna API request failed: {type(exc).__name__}",
        }

    currency = COUNTRY_CURRENCY_MAP.get(country_clean, "USD")
    raw_results = payload.get("results", [])

    cleaned_postings = []
    for item in raw_results:
        company_name = (item.get("company") or {}).get("display_name") or "Unknown Employer"
        loc_name = (item.get("location") or {}).get("display_name") or where
        cleaned_postings.append(
            {
                "job_id": str(item.get("id", "")),
                "title": (item.get("title") or "").strip(),
                "company": company_name.strip(),
                "location": loc_name.strip(),
                "description": (item.get("description") or "").strip(),
                "created": item.get("created"),
                "salary_min_annual": item.get("salary_min"),
                "salary_max_annual": item.get("salary_max"),
                "currency": currency,
                "redirect_url": item.get("redirect_url"),
            }
        )

    return {
        "total_available": payload.get("count", len(cleaned_postings)),
        "postings": cleaned_postings,
        "error": None,
    }


def normalize_and_dedupe_postings(raw_items: list[dict[str, Any]]) -> list[JobPosting]:
    """Convert raw tool dicts into typed JobPostings and remove cross-board duplicates."""
    deduped: list[JobPosting] = []
    seen_ids: set[str] = set()
    seen_signatures: set[tuple[str, str, str]] = set()

    for item in raw_items:
        job_id = str(item.get("job_id") or "").strip()
        title = str(item.get("title") or "").strip()
        company = str(item.get("company") or "Unknown Employer").strip()
        location = str(item.get("location") or "").strip()

        if not title:
            continue

        # Deduplicate by exact Adzuna ID or normalized (title, company, location) tuple
        signature = (title.lower(), company.lower(), location.lower())
        if (job_id and job_id in seen_ids) or signature in seen_signatures:
            continue

        if job_id:
            seen_ids.add(job_id)
        seen_signatures.add(signature)

        deduped.append(
            JobPosting(
                job_id=job_id or f"sig-{hash(signature)}",
                title=title,
                company=company,
                location=location,
                description=str(item.get("description") or ""),
                created=item.get("created"),
                salary_min_annual=item.get("salary_min_annual"),
                salary_max_annual=item.get("salary_max_annual"),
                currency=str(item.get("currency") or "USD"),
                redirect_url=item.get("redirect_url"),
            )
        )

    return deduped