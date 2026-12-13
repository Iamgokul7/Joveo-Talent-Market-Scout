"""
Job normalization, deduplication, and deterministic Demand & Volume analysis.

All numerical counts (total postings, unique employers, top hiring companies,
recency buckets, location distribution, and employment-type distribution) are
computed in pure Python so the LLM never guesses or invents statistics.
"""

from collections import Counter
from datetime import datetime, timezone
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from app.agent.schemas import JobPosting
from app.tools.jobs_api import normalize_adzuna_job

UNKNOWN_EMPLOYER_LABELS = {"unknown employer", "unknown", "confidential", "n/a", "unspecified", ""}


def _clean_key_token(text: str | None) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for duplicate matching."""
    if not text:
        return ""
    lowered = text.lower().strip()
    alnum = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", alnum).strip()


def _canonicalize_url(url: str | None) -> str:
    """Normalize a source URL by stripping query/fragment tracking parameters when path is specific."""
    if not url:
        return ""
    cleaned = url.strip()
    if not cleaned:
        return ""
    try:
        parts = urlsplit(cleaned)
        if not parts.scheme or not parts.netloc:
            return cleaned.lower()
        # Keep scheme + host + path when path identifies a specific posting
        path = parts.path.rstrip("/")
        if len(path) > 4:
            return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, "", ""))
        return cleaned.lower()
    except ValueError:
        return cleaned.lower()


def normalize_job_record(raw_job: Any, default_country: str = "us") -> dict[str, Any] | None:
    """
    Convert either an already-normalized JobPosting dict or a raw API dict into
    a validated `JobPosting` dictionary. Returns `None` if `raw_job` is not a dict.
    """
    if not isinstance(raw_job, dict):
        return None

    # Check if this record is already shaped like our internal JobPosting model
    if "job_id" in raw_job and "country_code" in raw_job and not isinstance(raw_job.get("company"), dict):
        country = str(raw_job.get("country_code") or default_country).strip().lower() or default_country
        title = re.sub(r"<[^>]+>", "", str(raw_job.get("title") or "")).strip() or "Untitled Role"
        company = str(raw_job.get("company") or "").strip() or "Unknown Employer"
        location = str(raw_job.get("location") or "").strip() or "Unspecified"
        description = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(raw_job.get("description") or ""))).strip()
        job_id = str(raw_job.get("job_id") or "").strip()
        if not job_id:
            job_id = f"{country}:{title}:{company}:{location}".lower()

        # Never treat predicted salaries or non-positive numbers as real disclosed pay
        if str(raw_job.get("salary_is_predicted") or "0").strip() == "1":
            sal_min, sal_max = None, None
        else:
            sal_min = _positive_float(raw_job.get("salary_min"))
            sal_max = _positive_float(raw_job.get("salary_max"))

        if sal_min is not None and sal_max is not None and sal_min > sal_max:
            sal_min, sal_max = sal_max, sal_min

        has_salary = sal_min is not None or sal_max is not None
        currency = (str(raw_job["currency"]).strip().upper() if raw_job.get("currency") and has_salary else None)
        period = raw_job.get("salary_period") if has_salary else None
        if period not in ("annual", "monthly", "daily", "hourly"):
            period = "annual" if has_salary else None

        posting = JobPosting(
            job_id=job_id,
            title=title,
            company=company,
            location=location,
            country_code=country,
            description=description,
            salary_min=sal_min,
            salary_max=sal_max,
            currency=currency,
            salary_period=period,
            employment_type=(str(raw_job["employment_type"]).strip() if raw_job.get("employment_type") else None),
            posted_at=(str(raw_job["posted_at"]).strip() if raw_job.get("posted_at") else None),
            source_url=(str(raw_job["source_url"]).strip() if raw_job.get("source_url") else None),
            source_platform=str(raw_job.get("source_platform") or "Adzuna").strip() or "Adzuna",
        )
        return posting.model_dump()

    # Otherwise normalize raw Adzuna response structure
    country = str(raw_job.get("country_code") or default_country).strip().lower() or default_country
    return normalize_adzuna_job(raw_job, country_code=country)


def _positive_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
        return num if num > 0 else None
    except (TypeError, ValueError):
        return None


def _record_completeness_score(job: dict[str, Any]) -> int:
    """Score how rich a duplicate posting is so we keep the copy with salary/description."""
    score = 0
    if job.get("salary_min") is not None or job.get("salary_max") is not None:
        score += 4
    if job.get("description"):
        score += min(3, len(str(job["description"])) // 80 + 1)
    if job.get("source_url"):
        score += 1
    if job.get("posted_at"):
        score += 1
    return score


def deduplicate_jobs(
    jobs: list[dict[str, Any]],
    default_country: str = "us",
) -> tuple[list[dict[str, Any]], int]:
    """
    Normalize and deduplicate job postings across overlapping queries and retries.

    Two postings are considered duplicates if ANY of these match:
    1. Same `(country_code, job_id)` source identifier.
    2. Same canonical `source_url` (when non-empty).
    3. Same normalized `(title, company, location)` signature (including a short
       description prefix when company is 'Unknown Employer' so distinct unnamed
       postings are not falsely collapsed).

    Returns `(unique_jobs, duplicates_removed_count)`.
    """
    unique_jobs: list[dict[str, Any]] = []
    id_to_index: dict[str, int] = {}
    url_to_index: dict[str, int] = {}
    composite_to_index: dict[tuple[str, ...], int] = {}
    duplicates_removed = 0

    for raw in jobs:
        job = normalize_job_record(raw, default_country=default_country)
        if job is None:
            continue

        country_token = _clean_key_token(job.get("country_code")) or default_country
        raw_id = str(job.get("job_id") or "").strip().lower()
        id_key = f"{country_token}:{raw_id}" if raw_id else ""

        url_key = _canonicalize_url(job.get("source_url"))

        title_token = _clean_key_token(job.get("title"))
        company_token = _clean_key_token(job.get("company"))
        location_token = _clean_key_token(job.get("location"))

        if company_token in UNKNOWN_EMPLOYER_LABELS:
            desc_prefix = _clean_key_token(str(job.get("description") or "")[:80])
            composite_key: tuple[str, ...] = (title_token, company_token, location_token, desc_prefix)
        else:
            composite_key = (title_token, company_token, location_token)

        existing_idx: int | None = None
        if id_key and id_key in id_to_index:
            existing_idx = id_to_index[id_key]
        elif url_key and url_key in url_to_index:
            existing_idx = url_to_index[url_key]
        elif composite_key in composite_to_index:
            existing_idx = composite_to_index[composite_key]

        if existing_idx is not None:
            duplicates_removed += 1
            # Keep whichever duplicate record carries richer salary/description fields
            if _record_completeness_score(job) > _record_completeness_score(unique_jobs[existing_idx]):
                unique_jobs[existing_idx] = job
        else:
            new_idx = len(unique_jobs)
            unique_jobs.append(job)
            if id_key:
                id_to_index[id_key] = new_idx
            if url_key:
                url_to_index[url_key] = new_idx
            composite_to_index[composite_key] = new_idx

    return unique_jobs, duplicates_removed


def _parse_iso_datetime(raw_date: str | None) -> datetime | None:
    """Parse common ISO-8601 date/timestamp strings returned by job APIs into UTC datetime."""
    if not raw_date:
        return None
    cleaned = raw_date.strip()
    if not cleaned:
        return None
    try:
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        # Try YYYY-MM-DD prefix fallback
        if len(cleaned) >= 10:
            try:
                dt = datetime.strptime(cleaned[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
                return dt
            except ValueError:
                return None
        return None


def analyze_demand(
    unique_jobs: list[dict[str, Any]],
    reference_now: datetime | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    """
    Compute deterministic Demand & Volume metrics from deduplicated postings.

    Calculates:
    - Total relevant postings
    - Unique named employers (and count of unnamed employer postings)
    - Top hiring companies with counts, percentages, and supporting job IDs
    - Posting recency distribution (last 7, 14, 30, >30 days, unknown)
    - Employment type distribution
    - Location distribution
    """
    total = len(unique_jobs)
    if total == 0:
        return {
            "total_postings": 0,
            "unique_employers": 0,
            "unknown_employer_postings": 0,
            "top_employers": [],
            "employer_concentration": {
                "single_posting_employers": 0,
                "multi_posting_employers": 0,
                "top_5_employer_share_percentage": 0.0,
            },
            "recency": {
                "last_7_days": 0,
                "last_14_days": 0,
                "last_30_days": 0,
                "older_than_30_days": 0,
                "unknown_date": 0,
                "newest_posting_date": None,
                "oldest_posting_date": None,
            },
            "employment_type_distribution": [],
            "location_distribution": [],
            "traceable_job_ids": [],
        }

    now_utc = (reference_now or datetime.now(timezone.utc)).astimezone(timezone.utc)

    employer_counts: Counter[str] = Counter()
    employer_display_names: dict[str, str] = {}
    employer_job_ids: dict[str, list[str]] = {}
    unknown_employer_postings = 0

    employment_counts: Counter[str] = Counter()
    location_counts: Counter[str] = Counter()

    last_7 = 0
    last_14 = 0
    last_30 = 0
    older_30 = 0
    unknown_date = 0
    parsed_dates: list[datetime] = []
    traceable_ids: list[str] = []

    for job in unique_jobs:
        jid = str(job.get("job_id") or "")
        if jid:
            traceable_ids.append(jid)

        raw_company = str(job.get("company") or "Unknown Employer").strip()
        company_key = _clean_key_token(raw_company)
        if company_key in UNKNOWN_EMPLOYER_LABELS:
            unknown_employer_postings += 1
        else:
            employer_counts[company_key] += 1
            employer_display_names.setdefault(company_key, raw_company)
            employer_job_ids.setdefault(company_key, []).append(jid)

        emp_type = str(job.get("employment_type") or "Unspecified").strip() or "Unspecified"
        employment_counts[emp_type] += 1

        loc = str(job.get("location") or "Unspecified").strip() or "Unspecified"
        location_counts[loc] += 1

        posted_dt = _parse_iso_datetime(job.get("posted_at"))
        if posted_dt is None:
            unknown_date += 1
        else:
            parsed_dates.append(posted_dt)
            age_days = max(0.0, (now_utc - posted_dt).total_seconds() / 86400.0)
            if age_days <= 7.0:
                last_7 += 1
            if age_days <= 14.0:
                last_14 += 1
            if age_days <= 30.0:
                last_30 += 1
            else:
                older_30 += 1

    top_employers = [
        {
            "company": employer_display_names[key],
            "postings_count": count,
            "share_percentage": round((count / total) * 100.0, 1),
            "job_ids": employer_job_ids[key],
        }
        for key, count in employer_counts.most_common(top_n)
    ]

    top_5_count = sum(c for _, c in employer_counts.most_common(5))
    single_posting_employers = sum(1 for c in employer_counts.values() if c == 1)
    multi_posting_employers = sum(1 for c in employer_counts.values() if c > 1)

    employment_distribution = [
        {
            "employment_type": label,
            "postings_count": count,
            "share_percentage": round((count / total) * 100.0, 1),
        }
        for label, count in employment_counts.most_common()
    ]

    location_distribution = [
        {
            "location": loc_label,
            "postings_count": count,
            "share_percentage": round((count / total) * 100.0, 1),
        }
        for loc_label, count in location_counts.most_common(top_n)
    ]

    return {
        "total_postings": total,
        "unique_employers": len(employer_counts),
        "unknown_employer_postings": unknown_employer_postings,
        "top_employers": top_employers,
        "employer_concentration": {
            "single_posting_employers": single_posting_employers,
            "multi_posting_employers": multi_posting_employers,
            "top_5_employer_share_percentage": round((top_5_count / total) * 100.0, 1),
        },
        "recency": {
            "last_7_days": last_7,
            "last_14_days": last_14,
            "last_30_days": last_30,
            "older_than_30_days": older_30,
            "unknown_date": unknown_date,
            "newest_posting_date": max(parsed_dates).date().isoformat() if parsed_dates else None,
            "oldest_posting_date": min(parsed_dates).date().isoformat() if parsed_dates else None,
        },
        "employment_type_distribution": employment_distribution,
        "location_distribution": location_distribution,
        "traceable_job_ids": traceable_ids,
    }
