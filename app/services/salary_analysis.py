"""
Deterministic salary and compensation normalization and percentile analysis.

Key Engineering Guarantees:
1. Missing salaries and Adzuna predicted salaries (`salary_is_predicted == '1'`)
   are strictly excluded — never treated as zero and never estimated.
2. Hourly, daily, and monthly pay figures are converted to annual equivalents
   using explicit, documented multipliers:
   - Hourly  × 2,080 (40 hours/week × 52 weeks)
   - Daily   × 260   (5 working days/week × 52 weeks)
   - Monthly × 12    (12 months/year)
3. Postings in a different currency than `target_currency` are converted only
   when a documented conversion rate exists in our configurable reference table
   (with an explicit disclosure note naming the static rate used). Unknown
   currencies are isolated and excluded rather than mixed.
4. All statistics (min, p25, median, p75, max, disclosure share) are calculated
   in pure Python — never delegated to LLM arithmetic.
"""

import json
import os
from typing import Any

# Standard full-time annualization multipliers
PERIOD_TO_ANNUAL_MULTIPLIER: dict[str, float] = {
    "hourly": 2080.0,
    "daily": 260.0,
    "monthly": 12.0,
    "annual": 1.0,
}

# Static reference exchange rates expressed as units of currency per 1.00 USD.
# Clearly documented as static reference rates (NOT live spot FX). Can be
# overridden via the `custom_rates_per_usd` argument or `CURRENCY_RATES_JSON` env var.
DEFAULT_REFERENCE_RATES_PER_USD: dict[str, float] = {
    "USD": 1.0,
    "INR": 84.0,
    "GBP": 0.79,
    "EUR": 0.92,
    "CAD": 1.38,
    "AUD": 1.53,
    "SGD": 1.34,
    "NZD": 1.67,
    "PLN": 4.02,
    "BRL": 5.75,
    "ZAR": 18.20,
}


def load_exchange_rates(custom_rates_per_usd: dict[str, float] | None = None) -> dict[str, float]:
    """
    Return currency units per 1 USD, merging defaults with optional env or caller overrides.
    """
    rates = dict(DEFAULT_REFERENCE_RATES_PER_USD)

    env_json = os.getenv("CURRENCY_RATES_JSON", "").strip()
    if env_json:
        try:
            parsed = json.loads(env_json)
            if isinstance(parsed, dict):
                for code, val in parsed.items():
                    fval = float(val)
                    if fval > 0:
                        rates[str(code).strip().upper()] = fval
        except (ValueError, TypeError):
            pass

    if custom_rates_per_usd:
        for code, val in custom_rates_per_usd.items():
            if val and float(val) > 0:
                rates[str(code).strip().upper()] = float(val)

    return rates


def compute_percentile(sorted_values: list[float], percentile: float) -> float:
    """
    Compute an exact linear-interpolated percentile (`0.0 <= percentile <= 1.0`)
    on a non-empty ascending list of floats.

    Works cleanly for small sample sizes (including N=1 and N=2) without raising
    exceptions.
    """
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty list.")
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]

    clamped_p = max(0.0, min(1.0, percentile))
    position = clamped_p * (n - 1)
    lower_idx = int(position)
    upper_idx = min(lower_idx + 1, n - 1)
    weight = position - lower_idx
    return sorted_values[lower_idx] * (1.0 - weight) + sorted_values[upper_idx] * weight


def format_currency_amount(amount: float, currency: str) -> str:
    """Format an annual salary number cleanly with currency code and thousands separators."""
    rounded = int(round(amount))
    return f"{currency} {rounded:,}"


def analyze_salaries(
    unique_jobs: list[dict[str, Any]],
    target_currency: str = "USD",
    custom_rates_per_usd: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Extract, normalize, and summarize employer-disclosed compensation across postings.
    """
    norm_target_currency = (target_currency or "USD").strip().upper()
    rates = load_exchange_rates(custom_rates_per_usd)
    total_postings = len(unique_jobs)

    if norm_target_currency not in rates:
        norm_target_currency = "USD"

    annual_mins: list[float] = []
    annual_maxes: list[float] = []
    annual_midpoints: list[float] = []
    supporting_job_ids: list[str] = []

    period_conversion_counts: dict[str, int] = {"hourly": 0, "daily": 0, "monthly": 0}
    currency_conversion_pairs: dict[str, tuple[int, float]] = {}
    skipped_unknown_currencies: dict[str, int] = {}

    for job in unique_jobs:
        # Double-check predicted salaries are excluded even if raw records were passed directly
        if str(job.get("salary_is_predicted") or "0").strip() == "1":
            continue

        raw_min = job.get("salary_min")
        raw_max = job.get("salary_max")

        s_min = float(raw_min) if isinstance(raw_min, (int, float)) and raw_min > 0 else None
        s_max = float(raw_max) if isinstance(raw_max, (int, float)) and raw_max > 0 else None

        if s_min is None and s_max is None:
            continue

        if s_min is not None and s_max is not None and s_min > s_max:
            s_min, s_max = s_max, s_min

        period = str(job.get("salary_period") or "annual").strip().lower()
        if period not in PERIOD_TO_ANNUAL_MULTIPLIER:
            continue
        multiplier = PERIOD_TO_ANNUAL_MULTIPLIER[period]

        source_currency = str(job.get("currency") or norm_target_currency).strip().upper()
        if source_currency not in rates:
            skipped_unknown_currencies[source_currency] = (
                skipped_unknown_currencies.get(source_currency, 0) + 1
            )
            continue

        # Convert source currency -> USD -> target_currency
        fx_factor = rates[norm_target_currency] / rates[source_currency]

        if period in period_conversion_counts:
            period_conversion_counts[period] += 1

        if source_currency != norm_target_currency:
            prev_count, _ = currency_conversion_pairs.get(source_currency, (0, fx_factor))
            currency_conversion_pairs[source_currency] = (prev_count + 1, fx_factor)

        conv_min = (s_min * multiplier * fx_factor) if s_min is not None else None
        conv_max = (s_max * multiplier * fx_factor) if s_max is not None else None

        if conv_min is not None and conv_max is not None:
            midpoint = (conv_min + conv_max) / 2.0
            annual_mins.append(conv_min)
            annual_maxes.append(conv_max)
        elif conv_min is not None:
            midpoint = conv_min
            annual_mins.append(conv_min)
            annual_maxes.append(conv_min)
        else:
            assert conv_max is not None
            midpoint = conv_max
            annual_mins.append(conv_max)
            annual_maxes.append(conv_max)

        annual_midpoints.append(midpoint)
        jid = str(job.get("job_id") or "")
        if jid:
            supporting_job_ids.append(jid)

    disclosed_count = len(annual_midpoints)
    disclosure_pct = round((disclosed_count / total_postings) * 100.0, 1) if total_postings > 0 else 0.0

    normalization_notes: list[str] = []
    limitations: list[str] = []

    if period_conversion_counts["hourly"] > 0:
        normalization_notes.append(
            f"Converted {period_conversion_counts['hourly']} hourly posting(s) to annual using 2,080 hours/year (40 hrs/week × 52 weeks)."
        )
    if period_conversion_counts["daily"] > 0:
        normalization_notes.append(
            f"Converted {period_conversion_counts['daily']} daily posting(s) to annual using 260 working days/year."
        )
    if period_conversion_counts["monthly"] > 0:
        normalization_notes.append(
            f"Converted {period_conversion_counts['monthly']} monthly posting(s) to annual using 12 months/year."
        )

    for src_curr, (count, factor) in sorted(currency_conversion_pairs.items()):
        normalization_notes.append(
            f"Converted {count} posting(s) from {src_curr} to {norm_target_currency} using configured static reference rate "
            f"(1 {src_curr} = {factor:.4f} {norm_target_currency}; static reference table, not live spot FX)."
        )
        limitations.append(
            f"Cross-currency conversion ({src_curr} -> {norm_target_currency}) used a static reference exchange rate table."
        )

    for bad_curr, count in sorted(skipped_unknown_currencies.items()):
        limitations.append(
            f"Excluded {count} posting(s) with unconfigured currency code '{bad_curr}' to prevent mixing incompatible currencies."
        )

    if disclosed_count == 0:
        if total_postings > 0:
            limitations.append(
                f"None of the {total_postings} collected postings disclosed employer salary ranges (predicted salaries are excluded)."
            )
        return {
            "currency": norm_target_currency,
            "period": "annual",
            "disclosed_postings_count": 0,
            "total_postings_count": total_postings,
            "disclosure_percentage": 0.0,
            "min_salary": None,
            "p25_salary": None,
            "median_salary": None,
            "p75_salary": None,
            "max_salary": None,
            "middle_50_range": None,
            "normalization_notes": normalization_notes,
            "limitations": limitations,
            "supporting_job_ids": [],
        }

    if disclosed_count < 5:
        limitations.append(
            f"Only {disclosed_count} of {total_postings} postings ({disclosure_pct}%) disclosed pay; salary percentiles are directional."
        )
    elif disclosure_pct < 25.0:
        limitations.append(
            f"Low salary disclosure rate ({disclosure_pct}%, {disclosed_count}/{total_postings} postings); undisclosed roles may differ."
        )

    sorted_midpoints = sorted(annual_midpoints)
    min_sal = round(min(annual_mins), 2)
    max_sal = round(max(annual_maxes), 2)
    p25_sal = round(compute_percentile(sorted_midpoints, 0.25), 2)
    med_sal = round(compute_percentile(sorted_midpoints, 0.50), 2)
    p75_sal = round(compute_percentile(sorted_midpoints, 0.75), 2)

    middle_50_str = (
        f"{format_currency_amount(p25_sal, norm_target_currency)} - "
        f"{format_currency_amount(p75_sal, norm_target_currency)} per year"
    )

    return {
        "currency": norm_target_currency,
        "period": "annual",
        "disclosed_postings_count": disclosed_count,
        "total_postings_count": total_postings,
        "disclosure_percentage": disclosure_pct,
        "min_salary": min_sal,
        "p25_salary": p25_sal,
        "median_salary": med_sal,
        "p75_salary": p75_sal,
        "max_salary": max_sal,
        "middle_50_range": middle_50_str,
        "normalization_notes": normalization_notes,
        "limitations": limitations,
        "supporting_job_ids": supporting_job_ids,
    }
