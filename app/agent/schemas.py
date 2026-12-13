"""
Pydantic data models for input validation, intermediate LLM structured outputs,
normalized job postings, batched skill extraction, and the final Market Brief.
"""

import re
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_validator

SUPPORTED_CURRENCIES = {
    "USD",
    "INR",
    "GBP",
    "EUR",
    "CAD",
    "AUD",
    "SGD",
    "NZD",
    "PLN",
    "BRL",
    "ZAR",
}

SUPPORTED_ADZUNA_COUNTRIES = {
    "us",
    "in",
    "gb",
    "ca",
    "au",
    "sg",
    "de",
    "fr",
    "nl",
    "pl",
    "br",
    "za",
    "nz",
    "at",
    "ch",
    "it",
    "es",
}


class HiringRequest(BaseModel):
    """Validated user hiring request entered at Stage 1 (Intake)."""

    role: str = Field(
        ...,
        description="Target job role or title requested by the user (e.g., 'Data Analyst').",
    )
    location: str = Field(
        ...,
        description="Target city, state/region, or country (e.g., 'Bangalore' or 'Austin, Texas').",
    )
    experience_level: str | None = Field(
        default=None,
        description="Optional seniority level (e.g., Entry-level, Mid-level, Senior, Lead).",
    )
    employment_type: str | None = Field(
        default=None,
        description="Optional contract type (e.g., Full-time, Part-time, Contract).",
    )
    work_arrangement: str | None = Field(
        default=None,
        description="Optional work mode (e.g., On-site, Hybrid, Remote).",
    )
    currency: str = Field(
        default="USD",
        description="3-letter ISO currency code for salary reporting (e.g., USD, INR, GBP).",
    )
    additional_requirements: str | None = Field(
        default=None,
        description="Optional extra skills, domain context, or hiring constraints.",
    )
    # Optional search preferences (Phase D form). When provided, plan_search applies
    # them as deterministic overrides on the LLM-generated SearchPlan.
    country_code: str | None = Field(
        default=None,
        description="Optional 2-letter Adzuna country code (e.g., 'in', 'us'). Empty = let the agent infer it.",
    )
    target_postings_count: int | None = Field(
        default=None, ge=5, le=250, description="Optional target number of postings to collect."
    )
    max_days_old: int | None = Field(
        default=None, ge=1, le=365, description="Optional maximum posting age in days."
    )

    @field_validator("country_code")
    @classmethod
    def validate_country_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not cleaned:
            return None
        if cleaned not in SUPPORTED_ADZUNA_COUNTRIES:
            supported = ", ".join(sorted(SUPPORTED_ADZUNA_COUNTRIES))
            raise ValueError(f"Unsupported country code '{value}'. Supported codes: {supported}.")
        return cleaned

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Job role must be at least 2 characters long.")
        if len(cleaned) > 120:
            raise ValueError("Job role must not exceed 120 characters.")
        if not re.search(r"[A-Za-z]", cleaned):
            raise ValueError("Job role must contain alphabetic characters (not only numbers/symbols).")
        return cleaned

    @field_validator("location")
    @classmethod
    def validate_location(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Location must be at least 2 characters long.")
        if len(cleaned) > 120:
            raise ValueError("Location must not exceed 120 characters.")
        if not re.search(r"[A-Za-z]", cleaned):
            raise ValueError("Location must contain alphabetic characters.")
        return cleaned

    @field_validator("currency")
    @classmethod
    def validate_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", cleaned):
            raise ValueError(
                f"Currency '{value}' must be a valid 3-letter ISO currency code (e.g., USD, INR, GBP)."
            )
        if cleaned not in SUPPORTED_CURRENCIES:
            supported_str = ", ".join(sorted(SUPPORTED_CURRENCIES))
            raise ValueError(
                f"Currency '{cleaned}' is not in supported currencies ({supported_str})."
            )
        return cleaned

    @field_validator("experience_level", "employment_type", "work_arrangement", "additional_requirements")
    @classmethod
    def strip_optional_strings(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None


class AmbiguityAssessment(BaseModel):
    """Structured LLM output for Stage 2 ambiguity detection."""

    is_clear: bool = Field(
        ...,
        description="True if the role and location are clear enough to search; False if clarification is needed.",
    )
    ambiguity_reasons: list[str] = Field(
        default_factory=list,
        description="Specific reasons why the request is ambiguous (empty when is_clear is True).",
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 concise, targeted clarifying questions when is_clear is False.",
    )

    @model_validator(mode="after")
    def check_questions_consistency(self) -> "AmbiguityAssessment":
        cleaned_questions = [q.strip() for q in self.clarifying_questions if q and q.strip()]
        # Enforce the assessment rule: ask between 1 and 3 targeted questions when pausing.
        if not self.is_clear:
            if len(cleaned_questions) == 0:
                raise ValueError(
                    "When is_clear is False, at least 1 clarifying question must be provided."
                )
            self.clarifying_questions = cleaned_questions[:3]
        else:
            self.clarifying_questions = []
        return self


class SearchPlan(BaseModel):
    """Structured search plan generated at Stage 3 before calling the jobs API tool."""

    primary_title: str = Field(
        ...,
        min_length=2,
        description="Primary canonical job title to search for (e.g., 'Data Analyst').",
    )
    alternative_titles: list[str] = Field(
        default_factory=list,
        description="2 to 4 closely related job title variations to improve recall.",
    )
    target_location: str = Field(
        ...,
        min_length=2,
        description="Normalized city or region string passed to the jobs API 'where' filter.",
    )
    country_code: str = Field(
        default="us",
        description="2-letter lowercase Adzuna country code (e.g., 'us', 'in', 'gb', 'ca', 'au').",
    )
    experience_level: str | None = Field(
        default=None,
        description="Target experience level filter or keyword hint, if specified.",
    )
    employment_type: str | None = Field(
        default=None,
        description="Employment type (e.g., 'full_time', 'part_time', 'contract'), if specified.",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Search date window in days (e.g., postings from the last 30 days).",
    )
    target_postings_count: int = Field(
        default=50,
        ge=5,
        le=250,
        description="Target number of relevant postings to collect.",
    )
    broadening_notes: str | None = Field(
        default=None,
        description="Explanation of how the plan was broadened during retry attempts, if applicable.",
    )

    @field_validator("country_code")
    @classmethod
    def validate_country_code(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not re.fullmatch(r"[a-z]{2}", cleaned):
            raise ValueError(f"country_code '{value}' must be a 2-letter ISO code (e.g., 'us', 'in').")
        return cleaned

    @field_validator("alternative_titles")
    @classmethod
    def clean_alternative_titles(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for title in values:
            cleaned = title.strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                result.append(cleaned)
        return result[:5]


class JobPosting(BaseModel):
    """Normalized representation of a single real job posting preserving source metadata."""

    job_id: str = Field(..., description="Original job identifier from the jobs API.")
    title: str = Field(..., description="Job title as published by the employer.")
    company: str = Field(default="Unknown Employer", description="Hiring company display name.")
    location: str = Field(default="Unspecified", description="Formatted job location.")
    country_code: str = Field(..., description="2-letter country code of the search endpoint.")
    description: str = Field(default="", description="Job posting snippet or full text.")
    salary_min: float | None = Field(default=None, description="Minimum disclosed salary, if any.")
    salary_max: float | None = Field(default=None, description="Maximum disclosed salary, if any.")
    currency: str | None = Field(default=None, description="ISO currency code for disclosed salary.")
    salary_period: Literal["annual", "monthly", "daily", "hourly"] | None = Field(
        default=None,
        description="Pay period if disclosed or unambiguously stated; never fabricated.",
    )
    employment_type: str | None = Field(
        default=None, description="Contract time/type (e.g., full_time, contract) if available."
    )
    posted_at: str | None = Field(
        default=None, description="ISO timestamp or date when the job was posted."
    )
    source_url: str | None = Field(
        default=None, description="Direct URL to the original job posting."
    )
    source_platform: str = Field(default="Adzuna", description="Name of the source jobs API.")


class PostingSkillsExtraction(BaseModel):
    """Skills extracted by the LLM for a single posting inside a batch."""

    job_id: str = Field(..., description="Exact job_id of the posting being analysed.")
    technical_skills: list[str] = Field(
        default_factory=list,
        description="Technical tools, languages, frameworks, platforms, or hard domain skills.",
    )
    professional_skills: list[str] = Field(
        default_factory=list,
        description="Professional, interpersonal, or methodological skills (e.g., Communication, Agile).",
    )


class BatchSkillsExtractionResult(BaseModel):
    """Structured LLM output for a single batch of job descriptions (up to batch_size postings)."""

    postings: list[PostingSkillsExtraction] = Field(
        default_factory=list,
        description="Per-posting extracted technical and professional skills for this batch.",
    )


class MarketInsight(BaseModel):
    """A single evidence-backed market finding with explicit confidence metadata."""

    finding: str = Field(..., min_length=5, description="Clear statement of the market insight.")
    supporting_evidence: str = Field(
        ...,
        min_length=5,
        description="Specific numbers, employers, skills, or salary figures supporting the finding.",
    )
    postings_count: int = Field(
        ...,
        ge=0,
        description="Exact number of analysed job postings backing this specific finding.",
    )
    confidence_level: Literal["High", "Medium", "Low"] = Field(
        ...,
        description="Confidence rating based on sample size and consistency.",
    )
    confidence_explanation: str = Field(
        ...,
        min_length=5,
        description="Why this confidence level was assigned based on posting count and data quality.",
    )


class CompensationInsights(BaseModel):
    """Deterministic compensation statistics embedded in the final MarketBrief."""

    currency: str = Field(default="USD", description="Normalized reporting ISO currency code.")
    period: str = Field(default="annual", description="Normalized reporting period (annual).")
    disclosed_postings_count: int = Field(default=0, ge=0)
    total_postings_count: int = Field(default=0, ge=0)
    disclosure_percentage: float = Field(default=0.0, ge=0.0, le=100.0)
    min_salary: float | None = Field(default=None)
    p25_salary: float | None = Field(default=None)
    median_salary: float | None = Field(default=None)
    p75_salary: float | None = Field(default=None)
    max_salary: float | None = Field(default=None)
    middle_50_range: str | None = Field(
        default=None,
        description="Formatted 25th-to-75th percentile annual salary range string.",
    )
    normalization_notes: list[str] = Field(
        default_factory=list,
        description="Documented period and currency conversion rules applied.",
    )


class SkillFrequencyItem(BaseModel):
    """Frequency and share of a single canonical skill across unique postings."""

    skill: str = Field(..., min_length=1)
    category: Literal["technical", "professional"] = Field(default="technical")
    postings_count: int = Field(..., ge=0)
    percentage_of_postings: float = Field(..., ge=0.0, le=100.0)


class SkillsInsights(BaseModel):
    """Deterministic aggregated skill statistics embedded in the final MarketBrief."""

    top_technical_skills: list[SkillFrequencyItem] = Field(default_factory=list)
    top_professional_skills: list[SkillFrequencyItem] = Field(default_factory=list)
    total_unique_skills_detected: int = Field(default=0, ge=0)
    technical_skill_mentions: int = Field(default=0, ge=0)
    professional_skill_mentions: int = Field(default=0, ge=0)
    batches_processed: int = Field(default=0, ge=0)
    failed_batches_count: int = Field(default=0, ge=0)


class Recommendations(BaseModel):
    """Actionable campaign and job-description recommendations derived from market data."""

    recommended_job_title: str = Field(
        ..., min_length=2, description="Recommended title to maximize candidate reach."
    )
    suggested_salary_band: str = Field(
        ...,
        min_length=3,
        description="Recommended competitive pay band (clearly marked if sample data is thin).",
    )
    priority_skills: list[str] = Field(
        default_factory=list,
        description="Most important skills to feature prominently in the job description.",
    )
    hiring_recommendations: list[str] = Field(
        default_factory=list,
        description="Practical sourcing, positioning, or ad-strategy recommendations for the client.",
    )
    data_vs_recommendation_note: str = Field(
        ...,
        min_length=10,
        description="Explicit note distinguishing directly observed market figures from strategic advice.",
    )


class RunNotes(BaseModel):
    """Complete execution provenance and audit metadata required in Stage 5."""

    original_request: dict[str, Any]
    clarifying_questions_asked: list[str] = Field(default_factory=list)
    clarification_answers_provided: dict[str, str] | str | None = None
    search_plan: dict[str, Any]
    search_queries_executed: list[dict[str, Any]] = Field(default_factory=list)
    postings_collected: int = Field(..., ge=0)
    unique_postings: int = Field(default=0, ge=0)
    postings_analysed: int = Field(..., ge=0)
    unique_employers: int = Field(..., ge=0)
    search_attempts: int = Field(..., ge=0)
    retries_used: int = Field(default=0, ge=0)
    assumptions: list[str] = Field(default_factory=list)
    data_limitations: list[str] = Field(default_factory=list)
    collection_warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Top-level Pydantic schema validating the final Stage 5 Talent Market Brief."""

    market_summary: str = Field(
        ...,
        min_length=20,
        description="2 to 3 concise sentences summarizing the market for this role and location.",
    )
    market_insights: list[MarketInsight] = Field(
        ...,
        min_length=1,
        description="List of traceable, confidence-tagged insights across demand, pay, and skills.",
    )
    compensation_insights: CompensationInsights = Field(
        default_factory=CompensationInsights,
        description="Deterministic Python-computed salary range, percentiles, and disclosure share.",
    )
    skills_insights: SkillsInsights = Field(
        default_factory=SkillsInsights,
        description="Batched, canonicalized technical and professional skill frequencies.",
    )
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"] = Field(
        ...,
        description="Overall hiring difficulty classification.",
    )
    hiring_outlook_explanation: str = Field(
        ...,
        min_length=10,
        description="One-line evidence-backed explanation justifying the selected hiring outlook.",
    )
    run_notes: RunNotes
