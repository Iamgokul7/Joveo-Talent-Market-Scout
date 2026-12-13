"""
Adzuna Jobs API client and LangChain @tool definition.

This module exposes `search_adzuna_jobs` as a structured LangChain tool so an
LLM (via `llm.bind_tools([search_adzuna_jobs])`) can decide which search queries,
locations, country endpoints, and filters to invoke when gathering postings.
"""

import logging
import re
import time
from typing import Any, Literal
import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

from app.agent.schemas import JobPosting, SUPPORTED_ADZUNA_COUNTRIES
from app.config import get_settings, require_adzuna_credentials

# Silence httpx/httpcore INFO request logging because Adzuna passes `app_id` and
# `app_key` as URL query parameters, which httpx would otherwise log verbatim.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

# Default native currency for each Adzuna country endpoint.
# Adzuna returns salaries in the local currency of the queried country endpoint.
COUNTRY_TO_CURRENCY: dict[str, str] = {
    "us": "USD",
    "in": "INR",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "nz": "NZD",
    "pl": "PLN",
    "br": "BRL",
    "za": "ZAR",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "at": "EUR",
    "it": "EUR",
    "es": "EUR",
    "ch": "EUR",
}


class AdzunaAPIError(RuntimeError):
    """Raised when the Adzuna API returns an unrecoverable error, rate limit, or timeout."""

    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class AdzunaSearchInput(BaseModel):
    """Validated input schema for the `search_adzuna_jobs` LangChain tool."""

    what: str = Field(
        ...,
        min_length=2,
        max_length=120,
        description="Primary job title or search keywords (e.g., 'Data Analyst' or 'Software Engineer').",
    )
    where: str | None = Field(
        default=None,
        max_length=120,
        description="Target city, state, or region (e.g., 'Bangalore', 'Austin', 'Texas'). Omit for nationwide.",
    )
    country: str = Field(
        default="us",
        description=(
            "2-letter lowercase ISO country code supported by Adzuna "
            "(e.g., 'in' for India, 'us' for United States, 'gb' for UK, 'ca' for Canada, 'au' for Australia)."
        ),
    )
    what_or: list[str] | None = Field(
        default=None,
        description="Optional alternative title keywords matched with OR logic.",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Only return postings published within this many days.",
    )
    results_per_page: int = Field(
        default=25,
        ge=1,
        le=50,
        description="Number of postings to retrieve per page (Adzuna allows up to 50).",
    )
    page: int = Field(
        default=1,
        ge=1,
        le=10,
        description="1-based page index for pagination.",
    )
    employment_type: Literal["full_time", "part_time", "contract", "permanent"] | None = Field(
        default=None,
        description="Optional employment type filter supported by Adzuna.",
    )

    @field_validator("what")
    @classmethod
    def clean_what(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Search query 'what' must be at least 2 characters.")
        return cleaned

    @field_validator("where")
    @classmethod
    def clean_where(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("country")
    @classmethod
    def validate_country(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if cleaned not in SUPPORTED_ADZUNA_COUNTRIES:
            supported = ", ".join(sorted(SUPPORTED_ADZUNA_COUNTRIES))
            raise ValueError(
                f"Unsupported Adzuna country code '{value}'. Supported codes: {supported}."
            )
        return cleaned


def _infer_salary_period(
    raw_item: dict[str, Any],
    salary_min: float | None,
    salary_max: float | None,
) -> Literal["annual", "monthly", "daily", "hourly"] | None:
    """
    Determine the pay period for a disclosed salary without inventing missing data.

    Adzuna's API documentation specifies annualized salary fields (`salary_min` /
    `salary_max`), EXCEPT when job descriptions explicitly quote an hourly, daily,
    or monthly rate that a publisher passed unscaled. We inspect explicit text
    cues and value thresholds to avoid mixing hourly wages with annual salaries.
    """
    if salary_min is None and salary_max is None:
        return None

    description = str(raw_item.get("description") or "").lower()
    title = str(raw_item.get("title") or "").lower()
    combined_text = f"{title} {description}"

    representative = salary_max if salary_max is not None else (salary_min or 0.0)

    # Very small numeric values (< 250) with hourly markers or typical hourly ranges
    if representative > 0 and representative < 250:
        return "hourly"
    if re.search(r"\b(per\s+hour|/hr\b|/hour\b|hourly)\b", combined_text) and representative < 500:
        return "hourly"
    if re.search(r"\b(per\s+day|/day\b|daily\s+rate)\b", combined_text) and representative < 3000:
        return "daily"
    if re.search(r"\b(per\s+month|/month\b|/mo\b|monthly)\b", combined_text) and representative < 15000:
        return "monthly"

    # Adzuna standardizes normal salary_min / salary_max fields to annual amounts.
    return "annual"


def normalize_adzuna_job(raw_item: dict[str, Any], country_code: str) -> dict[str, Any]:
    """
    Validate and normalize a single raw Adzuna job object into a clean JobPosting dict.

    Missing optional fields (such as undisclosed salary or contract type) remain
    None rather than being guessed or filled with placeholder zeros.
    """
    raw_id = str(raw_item.get("id") or raw_item.get("adref") or "").strip()
    raw_title = str(raw_item.get("title") or "").strip()
    # Strip HTML bold tags sometimes returned in Adzuna snippets/titles
    clean_title = re.sub(r"<[^>]+>", "", raw_title).strip() or "Untitled Role"

    company_obj = raw_item.get("company")
    if isinstance(company_obj, dict):
        company_name = str(company_obj.get("display_name") or "Unknown Employer").strip()
    else:
        company_name = "Unknown Employer"

    location_obj = raw_item.get("location")
    if isinstance(location_obj, dict):
        location_name = str(location_obj.get("display_name") or "Unspecified").strip()
    else:
        location_name = "Unspecified"

    raw_desc = str(raw_item.get("description") or "").strip()
    clean_desc = re.sub(r"<[^>]+>", " ", raw_desc)
    clean_desc = re.sub(r"\s+", " ", clean_desc).strip()

    def _to_positive_float(val: Any) -> float | None:
        if val is None or val == "":
            return None
        try:
            parsed = float(val)
            return parsed if parsed > 0 else None
        except (TypeError, ValueError):
            return None

    # Ignore Adzuna's predicted/estimated salaries (`salary_is_predicted == "1"`)
    # so we never mistake an Adzuna estimate for employer-disclosed pay!
    is_predicted = str(raw_item.get("salary_is_predicted") or "0").strip() == "1"
    if is_predicted:
        salary_min = None
        salary_max = None
    else:
        salary_min = _to_positive_float(raw_item.get("salary_min"))
        salary_max = _to_positive_float(raw_item.get("salary_max"))

    if salary_min is not None and salary_max is not None and salary_min > salary_max:
        salary_min, salary_max = salary_max, salary_min

    has_salary = salary_min is not None or salary_max is not None
    currency = COUNTRY_TO_CURRENCY.get(country_code.lower()) if has_salary else None
    salary_period = _infer_salary_period(raw_item, salary_min, salary_max) if has_salary else None

    contract_time = raw_item.get("contract_time")
    contract_type = raw_item.get("contract_type")
    emp_parts = [str(p).strip() for p in (contract_time, contract_type) if p]
    employment_type = ", ".join(emp_parts) if emp_parts else None

    posted_at = str(raw_item.get("created") or "").strip() or None
    source_url = str(raw_item.get("redirect_url") or "").strip() or None

    # Build deterministic fallback job_id if Adzuna omitted id
    if not raw_id:
        raw_id = f"{country_code}:{clean_title}:{company_name}:{location_name}".lower()

    posting = JobPosting(
        job_id=raw_id,
        title=clean_title,
        company=company_name,
        location=location_name,
        country_code=country_code.lower(),
        description=clean_desc,
        salary_min=salary_min,
        salary_max=salary_max,
        currency=currency,
        salary_period=salary_period,
        employment_type=employment_type,
        posted_at=posted_at,
        source_url=source_url,
        source_platform="Adzuna",
    )
    return posting.model_dump()


def fetch_adzuna_postings(
    params: AdzunaSearchInput,
    max_rate_limit_retries: int = 1,
    backoff_seconds: float = 1.5,
) -> dict[str, Any]:
    """
    Execute a single paginated HTTP GET request against the Adzuna Jobs API.

    Handles timeouts, HTTP 429 rate limits (with bounded retry), authentication
    failures, and malformed payloads cleanly.
    """
    settings = get_settings()
    app_id, app_key = require_adzuna_credentials(settings)

    url = f"{settings.adzuna_base_url}/{params.country}/search/{params.page}"
    query_params: dict[str, Any] = {
        "app_id": app_id,
        "app_key": app_key,
        "what": params.what,
        "results_per_page": params.results_per_page,
        "max_days_old": params.max_days_old,
        "content-type": "application/json",
    }

    if params.where:
        query_params["where"] = params.where
    if params.what_or:
        cleaned_or = [w.strip() for w in params.what_or if w and w.strip()]
        if cleaned_or:
            query_params["what_or"] = " ".join(cleaned_or)

    if params.employment_type == "full_time":
        query_params["full_time"] = 1
    elif params.employment_type == "part_time":
        query_params["part_time"] = 1
    elif params.employment_type == "contract":
        query_params["contract"] = 1
    elif params.employment_type == "permanent":
        query_params["permanent"] = 1

    attempt = 0
    while True:
        try:
            with httpx.Client(timeout=settings.adzuna_timeout_seconds, follow_redirects=True) as client:
                response = client.get(url, params=query_params)
        except httpx.TimeoutException as exc:
            raise AdzunaAPIError(
                f"Adzuna API request timed out after {settings.adzuna_timeout_seconds}s "
                f"for query '{params.what}' in '{params.where or params.country}'.",
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise AdzunaAPIError(
                f"Network error while contacting Adzuna API: {exc.__class__.__name__}.",
                retryable=True,
            ) from exc

        if response.status_code == 429:
            if attempt < max_rate_limit_retries:
                attempt += 1
                time.sleep(backoff_seconds * attempt)
                continue
            raise AdzunaAPIError(
                "Adzuna API rate limit exceeded (HTTP 429). Please wait a moment before retrying.",
                status_code=429,
                retryable=True,
            )

        if response.status_code in (401, 403):
            raise AdzunaAPIError(
                "Adzuna API authentication failed (HTTP 401/403). "
                "Verify ADZUNA_APP_ID and ADZUNA_APP_KEY in your .env file.",
                status_code=response.status_code,
                retryable=False,
            )

        if response.status_code >= 400:
            raise AdzunaAPIError(
                f"Adzuna API returned HTTP {response.status_code} for country='{params.country}'.",
                status_code=response.status_code,
                retryable=response.status_code >= 500,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise AdzunaAPIError("Adzuna API returned invalid JSON.", retryable=False) from exc

        if not isinstance(payload, dict):
            raise AdzunaAPIError("Unexpected Adzuna API response structure (expected JSON object).")

        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raw_results = []

        normalized_jobs = [
            normalize_adzuna_job(item, country_code=params.country)
            for item in raw_results
            if isinstance(item, dict)
        ]

        total_available = payload.get("count")
        try:
            total_count = int(total_available) if total_available is not None else len(normalized_jobs)
        except (TypeError, ValueError):
            total_count = len(normalized_jobs)

        return {
            "query": {
                "what": params.what,
                "where": params.where,
                "country": params.country,
                "page": params.page,
                "max_days_old": params.max_days_old,
                "employment_type": params.employment_type,
            },
            "total_available_estimate": total_count,
            "returned_count": len(normalized_jobs),
            "jobs": normalized_jobs,
        }


@tool("search_adzuna_jobs", args_schema=AdzunaSearchInput)
def search_adzuna_jobs(
    what: str,
    where: str | None = None,
    country: str = "us",
    what_or: list[str] | None = None,
    max_days_old: int = 30,
    results_per_page: int = 25,
    page: int = 1,
    employment_type: Literal["full_time", "part_time", "contract", "permanent"] | None = None,
) -> dict[str, Any]:
    """
    Search real live job postings from the Adzuna Jobs API for a given job role and location.

    Use this tool to gather real market postings for a target title (`what`),
    city/state (`where`), and 2-letter country code (`country`, e.g., 'in' for India,
    'us' for USA, 'gb' for UK). Returns normalized job postings with company,
    location, description, disclosed salary (excluding predicted estimates), and source URL.
    """
    validated_input = AdzunaSearchInput(
        what=what,
        where=where,
        country=country,
        what_or=what_or,
        max_days_old=max_days_old,
        results_per_page=results_per_page,
        page=page,
        employment_type=employment_type,
    )
    return fetch_adzuna_postings(validated_input)
