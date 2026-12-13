"""
Phase C unit tests for Salary & Compensation analysis (`salary_analysis.py`)
and Batched Skills analysis (`skills_analysis.py`), including >200-posting
batch processing and failed-batch recovery.
"""

from typing import Any

from app.agent.schemas import BatchSkillsExtractionResult, PostingSkillsExtraction
from app.services.salary_analysis import analyze_salaries
from app.services.skills_analysis import analyze_skills_in_batches, canonicalize_skill


def test_salary_period_conversions_missing_and_predicted_exclusion():
    """
    Verify hourly (×2080), daily (×260), monthly (×12), and annual (×1) conversions,
    while strictly excluding missing salaries and Adzuna predicted estimates.
    """
    jobs = [
        # Hourly: $50/hr -> $104,000 annual
        {
            "job_id": "s1",
            "salary_min": 50.0,
            "salary_max": 50.0,
            "currency": "USD",
            "salary_period": "hourly",
        },
        # Daily: $500/day -> $130,000 annual
        {
            "job_id": "s2",
            "salary_min": 500.0,
            "salary_max": 500.0,
            "currency": "USD",
            "salary_period": "daily",
        },
        # Monthly: $12,000/mo -> $144,000 annual
        {
            "job_id": "s3",
            "salary_min": 12000.0,
            "salary_max": 12000.0,
            "currency": "USD",
            "salary_period": "monthly",
        },
        # Annual range: $150,000 - $170,000 -> midpoint $160,000
        {
            "job_id": "s4",
            "salary_min": 150000.0,
            "salary_max": 170000.0,
            "currency": "USD",
            "salary_period": "annual",
        },
        # Missing salary -> must NOT be counted as $0
        {
            "job_id": "s5",
            "salary_min": None,
            "salary_max": None,
            "currency": None,
            "salary_period": None,
        },
        # Predicted salary -> must be ignored completely
        {
            "job_id": "s6",
            "salary_min": 300000.0,
            "salary_max": 350000.0,
            "currency": "USD",
            "salary_period": "annual",
            "salary_is_predicted": "1",
        },
    ]

    result = analyze_salaries(jobs, target_currency="USD")

    # 4 real disclosing jobs out of 6 total = 66.7%
    assert result["disclosed_postings_count"] == 4
    assert result["total_postings_count"] == 6
    assert result["disclosure_percentage"] == 66.7

    # Sorted annual midpoints: [104000, 130000, 144000, 160000]
    # min=104000, max=170000 (upper end of s4)
    # p25: pos = 0.25*3 = 0.75 -> 104000*0.25 + 130000*0.75 = 123500.0
    # median: pos = 0.50*3 = 1.50 -> (130000 + 144000)/2 = 137000.0
    # p75: pos = 0.75*3 = 2.25 -> 144000*0.75 + 160000*0.25 = 148000.0
    assert result["min_salary"] == 104000.0
    assert result["p25_salary"] == 123500.0
    assert result["median_salary"] == 137000.0
    assert result["p75_salary"] == 148000.0
    assert result["max_salary"] == 170000.0
    assert "USD 123,500 - USD 148,000 per year" == result["middle_50_range"]
    assert len(result["normalization_notes"]) == 3


def test_salary_multi_currency_conversion_and_unknown_currency_isolation():
    """
    Known foreign currencies convert transparently using the documented table and
    emit a static-FX limitation warning, while unknown currencies are excluded.
    """
    jobs = [
        {"job_id": "c1", "salary_min": 100000, "salary_max": 100000, "currency": "USD", "salary_period": "annual"},
        # 8,400,000 INR at custom rate 84 INR/USD -> 100,000 USD
        {"job_id": "c2", "salary_min": 8400000, "salary_max": 8400000, "currency": "INR", "salary_period": "annual"},
        # Unknown currency 'KWD' -> excluded safely rather than mixed
        {"job_id": "c3", "salary_min": 30000, "salary_max": 30000, "currency": "KWD", "salary_period": "annual"},
    ]

    result = analyze_salaries(
        jobs,
        target_currency="USD",
        custom_rates_per_usd={"USD": 1.0, "INR": 84.0},
    )

    assert result["disclosed_postings_count"] == 2
    assert result["median_salary"] == 100000.0
    assert any("INR to USD" in n for n in result["normalization_notes"])
    assert any("static reference exchange rate" in lim for lim in result["limitations"])
    assert any("KWD" in lim for lim in result["limitations"])


def test_canonical_skill_aliases_and_per_posting_deduplication():
    """
    Equivalent variants ('JS' -> 'JavaScript', 'Postgres'/'Postgre' -> 'PostgreSQL',
    'Node' -> 'Node.js') merge cleanly and are counted at most once per posting.
    """
    assert canonicalize_skill("JS") == "JavaScript"
    assert canonicalize_skill("Postgre") == "PostgreSQL"
    assert canonicalize_skill("Postgres") == "PostgreSQL"
    assert canonicalize_skill("Node") == "Node.js"
    assert canonicalize_skill("PowerBI") == "Power BI"

    class DuplicateVariantMockLLM:
        def with_structured_output(self, schema: Any):
            class _Runner:
                def invoke(self, messages: Any):
                    return BatchSkillsExtractionResult(
                        postings=[
                            # Mentions Postgres, PostgreSQL, and Postgre in ONE job!
                            PostingSkillsExtraction(
                                job_id="job-1",
                                technical_skills=["Postgres", "PostgreSQL", "Postgre", "JS", "JavaScript", "Node"],
                                professional_skills=["Written Communication", "Verbal Communication"],
                            ),
                            PostingSkillsExtraction(
                                job_id="job-2",
                                technical_skills=["PostgreSQL", "Python"],
                                professional_skills=["Problem-Solving"],
                            ),
                        ]
                    )

            return _Runner()

    postings = [
        {"job_id": "job-1", "title": "Full Stack Engineer", "description": "Postgres, JS, Node."},
        {"job_id": "job-2", "title": "Backend Engineer", "description": "PostgreSQL and Python."},
    ]

    stats = analyze_skills_in_batches(postings, llm=DuplicateVariantMockLLM(), batch_size=40)
    tech_map = {item["skill"]: item for item in stats["top_technical_skills"]}
    prof_map = {item["skill"]: item for item in stats["top_professional_skills"]}

    # PostgreSQL appeared in BOTH job-1 (3 times via aliases) and job-2 -> count MUST be 2 (100%), not 4!
    assert tech_map["PostgreSQL"]["postings_count"] == 2
    assert tech_map["PostgreSQL"]["percentage_of_postings"] == 100.0
    assert tech_map["JavaScript"]["postings_count"] == 1
    assert tech_map["JavaScript"]["percentage_of_postings"] == 50.0
    assert tech_map["Node.js"]["postings_count"] == 1
    assert prof_map["Communication"]["postings_count"] == 1


def test_more_than_200_postings_batched_and_failed_batch_recovered():
    """
    215 postings with `batch_size=40` must split into 6 batches (40,40,40,40,40,15).
    If batch #3 fails with an LLM exception, fallback extraction preserves those 40
    postings so all 215 postings are analysed without data loss.
    """
    import re

    postings = [
        {
            "job_id": f"bulk-{i}",
            "title": "Software Engineer",
            "description": "Experience with Python, Docker, AWS, and Agile collaboration.",
        }
        for i in range(1, 216)
    ]

    batch_calls = {"count": 0}

    class PartiallyFailingBatchLLM:
        def with_structured_output(self, schema: Any):
            class _Runner:
                def invoke(self, messages: Any):
                    batch_calls["count"] += 1
                    if batch_calls["count"] == 3:
                        raise RuntimeError("Simulated LLM context/rate error on batch 3")
                    prompt_text = "\n".join(getattr(m, "content", str(m)) for m in messages)
                    jids = re.findall(r"\[job_id=([^\]]+)\]", prompt_text)
                    return BatchSkillsExtractionResult(
                        postings=[
                            PostingSkillsExtraction(
                                job_id=jid,
                                technical_skills=["Python", "Docker", "AWS"],
                                professional_skills=["Agile"],
                            )
                            for jid in jids
                        ]
                    )

            return _Runner()

    stats = analyze_skills_in_batches(postings, llm=PartiallyFailingBatchLLM(), batch_size=40)

    assert stats["total_postings_analysed"] == 215
    assert stats["batches_processed"] == 6
    assert batch_calls["count"] == 6
    assert stats["failed_batches_count"] == 1
    assert len(stats["batch_errors"]) == 1

    tech_map = {item["skill"]: item for item in stats["top_technical_skills"]}
    # Both the 5 LLM batches (175 jobs) and 1 fallback batch (40 jobs) had Python, Docker, AWS -> 215!
    assert tech_map["Python"]["postings_count"] == 215
    assert tech_map["Python"]["percentage_of_postings"] == 100.0
    assert tech_map["Docker"]["postings_count"] == 215
