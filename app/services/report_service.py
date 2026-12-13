"""
Market Brief data-integrity verification, deterministic fallback synthesis,
and JSON / Markdown report exporters.

This service guarantees that every numerical figure in `MarketBrief` (posting
counts, unique employers, compensation percentiles, skill counts, search
retries) comes from deterministic Python calculations and never from invented
LLM arithmetic.
"""

from typing import Any, Literal

from app.agent.schemas import (
    CompensationInsights,
    MarketBrief,
    MarketInsight,
    Recommendations,
    RunNotes,
    SkillFrequencyItem,
    SkillsInsights,
)
from app.agent.state import ScoutState
from app.services.salary_analysis import format_currency_amount


def calibrate_confidence(
    supporting_count: int,
    total_postings: int,
) -> tuple[Literal["High", "Medium", "Low"], str]:
    """
    Assign a transparent, reproducible confidence rating based on sample support.

    Thresholds:
    - High:   >= 20 total postings analysed AND >= 10 postings directly support the finding.
    - Medium: >= 8 total postings analysed AND >= 4 postings directly support the finding.
    - Low:    < 8 total postings analysed OR < 4 supporting postings (directional only).
    """
    if total_postings >= 20 and supporting_count >= 10:
        return (
            "High",
            f"Strong, consistent evidence backed by {supporting_count} of {total_postings} analysed postings.",
        )
    if total_postings >= 8 and supporting_count >= 4:
        return (
            "Medium",
            f"Moderate sample support ({supporting_count} of {total_postings} postings); interpret with context.",
        )
    return (
        "Low",
        f"Thin sample ({supporting_count} of {total_postings} postings); treat as directional rather than conclusive.",
    )


def build_deterministic_sections(
    state: ScoutState,
) -> tuple[CompensationInsights, SkillsInsights, RunNotes]:
    """Build the exact CompensationInsights, SkillsInsights, and RunNotes from state."""
    salary_data = state.get("salary_analysis") or {}
    skills_data = state.get("skills_analysis") or {}
    demand_data = state.get("demand_analysis") or {}
    validated_req = state.get("validated_request") or {}

    comp_insights = CompensationInsights(
        currency=str(salary_data.get("currency") or validated_req.get("currency") or "USD"),
        period="annual",
        disclosed_postings_count=int(salary_data.get("disclosed_postings_count") or 0),
        total_postings_count=int(salary_data.get("total_postings_count") or len(state.get("unique_jobs") or [])),
        disclosure_percentage=float(salary_data.get("disclosure_percentage") or 0.0),
        min_salary=salary_data.get("min_salary"),
        p25_salary=salary_data.get("p25_salary"),
        median_salary=salary_data.get("median_salary"),
        p75_salary=salary_data.get("p75_salary"),
        max_salary=salary_data.get("max_salary"),
        middle_50_range=salary_data.get("middle_50_range"),
        normalization_notes=list(salary_data.get("normalization_notes") or []),
    )

    tech_items = [
        SkillFrequencyItem.model_validate(item)
        for item in (skills_data.get("top_technical_skills") or [])[:10]
    ]
    prof_items = [
        SkillFrequencyItem.model_validate(item)
        for item in (skills_data.get("top_professional_skills") or [])[:10]
    ]

    skills_insights = SkillsInsights(
        top_technical_skills=tech_items,
        top_professional_skills=prof_items,
        total_unique_skills_detected=int(skills_data.get("total_unique_skills_detected") or 0),
        technical_skill_mentions=int(skills_data.get("technical_skill_mentions") or 0),
        professional_skill_mentions=int(skills_data.get("professional_skill_mentions") or 0),
        batches_processed=int(skills_data.get("batches_processed") or 0),
        failed_batches_count=int(skills_data.get("failed_batches_count") or 0),
    )

    unique_count = len(state.get("unique_jobs") or [])
    raw_collected_count = len(state.get("normalized_jobs") or [])
    if raw_collected_count < unique_count:
        raw_collected_count = unique_count

    # Combine data limitations and any analysis errors without duplicates
    combined_limitations: list[str] = []
    for msg in list(state.get("data_limitations") or []) + list(state.get("analysis_errors") or []):
        if msg and msg not in combined_limitations:
            combined_limitations.append(msg)

    combined_assumptions: list[str] = []
    for msg in list(state.get("assumptions") or []):
        if msg and msg not in combined_assumptions:
            combined_assumptions.append(msg)

    run_notes = RunNotes(
        original_request=dict(state.get("raw_request") or validated_req),
        clarifying_questions_asked=list(state.get("clarifying_questions") or []),
        clarification_answers_provided=state.get("clarification_answers"),
        search_plan=dict(state.get("search_plan") or {}),
        search_queries_executed=list(state.get("search_history") or []),
        postings_collected=raw_collected_count,
        unique_postings=unique_count,
        postings_analysed=unique_count,
        unique_employers=int(demand_data.get("unique_employers") or 0),
        search_attempts=int(state.get("search_attempts") or 0),
        retries_used=int(state.get("retry_count") or 0),
        assumptions=combined_assumptions,
        data_limitations=combined_limitations,
        collection_warnings=list(state.get("collection_warnings") or []),
    )

    return comp_insights, skills_insights, run_notes


def enforce_brief_data_integrity(brief: MarketBrief, state: ScoutState) -> MarketBrief:
    """
    Pin all quantitative sections of an LLM-authored MarketBrief to exact Python
    calculations and ensure insight posting counts and confidence levels cannot
    exceed the real collected sample size.
    """
    comp_insights, skills_insights, run_notes = build_deterministic_sections(state)
    total_unique = run_notes.unique_postings

    rank_map = {"Low": 0, "Medium": 1, "High": 2}
    verified_insights: list[MarketInsight] = []

    for item in brief.market_insights:
        clamped_count = max(0, min(item.postings_count, total_unique))
        max_allowed_level, calibrated_reason = calibrate_confidence(clamped_count, total_unique)

        chosen_level = item.confidence_level
        chosen_explanation = item.confidence_explanation

        # Prevent overstating confidence when sample size is small
        if rank_map[chosen_level] > rank_map[max_allowed_level]:
            chosen_level = max_allowed_level
            chosen_explanation = calibrated_reason

        verified_insights.append(
            MarketInsight(
                finding=item.finding,
                supporting_evidence=item.supporting_evidence,
                postings_count=clamped_count,
                confidence_level=chosen_level,
                confidence_explanation=chosen_explanation,
            )
        )

    return MarketBrief(
        market_summary=brief.market_summary,
        market_insights=verified_insights,
        compensation_insights=comp_insights,
        skills_insights=skills_insights,
        recommendations=brief.recommendations,
        hiring_outlook=brief.hiring_outlook,
        hiring_outlook_explanation=brief.hiring_outlook_explanation,
        run_notes=run_notes,
    )


def build_fallback_market_brief(
    state: ScoutState,
    fallback_reason: str | None = None,
) -> MarketBrief:
    """
    Construct a 100% evidence-backed MarketBrief purely from deterministic Python
    statistics when 0 postings were found or when the LLM structured call fails.
    """
    comp_insights, skills_insights, run_notes = build_deterministic_sections(state)
    if fallback_reason and fallback_reason not in run_notes.data_limitations:
        run_notes.data_limitations.append(fallback_reason)

    req = state.get("validated_request") or {}
    plan = state.get("search_plan") or {}
    demand = state.get("demand_analysis") or {}

    role_label = str(plan.get("primary_title") or req.get("role") or "Target Role")
    loc_label = str(plan.get("target_location") or req.get("location") or "Target Location")
    total_unique = run_notes.unique_postings
    unique_employers = run_notes.unique_employers

    if total_unique == 0:
        summary = (
            f"No live job postings matching '{role_label}' in '{loc_label}' were returned across "
            f"{run_notes.search_attempts} search attempt(s) ({run_notes.retries_used} broadening retries). "
            "Because zero postings were observed, no employer, salary, or skill statistics are inferred."
        )
        insights = [
            MarketInsight(
                finding=f"Zero active postings observed for '{role_label}' in '{loc_label}'.",
                supporting_evidence=(
                    f"Executed {len(run_notes.search_queries_executed)} query call(s) across "
                    f"{run_notes.search_attempts} attempt(s) with 0 matching listings."
                ),
                postings_count=0,
                confidence_level="Low",
                confidence_explanation="Zero postings returned; may reflect niche naming, location spelling, or API coverage.",
            )
        ]
        recommendations = Recommendations(
            recommended_job_title=role_label,
            suggested_salary_band="Insufficient disclosed market salary data (0 postings collected).",
            priority_skills=[],
            hiring_recommendations=[
                "Broaden title taxonomy to adjacent standard titles and consider regional or remote talent pools.",
                "Benchmark compensation internally before publishing, as public job-ad pay data is unavailable.",
            ],
            data_vs_recommendation_note=(
                "Zero postings were observed directly; recommendations above are general recruitment fallback guidance."
            ),
        )
        return MarketBrief(
            market_summary=summary,
            market_insights=insights,
            compensation_insights=comp_insights,
            skills_insights=skills_insights,
            recommendations=recommendations,
            hiring_outlook="Hard to fill",
            hiring_outlook_explanation=(
                f"Zero public job ads matched '{role_label}' in '{loc_label}' even after search broadening, indicating a very thin or niche local market."
            ),
            run_notes=run_notes,
        )

    # Non-zero deterministic fallback brief
    top_emp_list = demand.get("top_employers") or []
    top_emp_names = ", ".join(
        f"{e['company']} ({e['postings_count']})" for e in top_emp_list[:3]
    ) or "various employers"

    summary = (
        f"Collected and analysed {total_unique} unique job posting(s) for '{role_label}' in '{loc_label}' "
        f"across {unique_employers} named employer(s). "
        f"Active hiring is led by {top_emp_names}, with {comp_insights.disclosure_percentage}% of postings disclosing compensation."
    )

    insights: list[MarketInsight] = []
    dem_level, dem_reason = calibrate_confidence(total_unique, total_unique)
    insights.append(
        MarketInsight(
            finding=f"{total_unique} active unique postings identified across {unique_employers} named employers.",
            supporting_evidence=f"Top hiring employers: {top_emp_names}.",
            postings_count=total_unique,
            confidence_level=dem_level,
            confidence_explanation=dem_reason,
        )
    )

    if comp_insights.disclosed_postings_count > 0 and comp_insights.median_salary is not None:
        sal_level, sal_reason = calibrate_confidence(
            comp_insights.disclosed_postings_count, total_unique
        )
        med_fmt = format_currency_amount(comp_insights.median_salary, comp_insights.currency)
        insights.append(
            MarketInsight(
                finding=f"Disclosed annual median pay is {med_fmt} ({comp_insights.middle_50_range}).",
                supporting_evidence=(
                    f"{comp_insights.disclosed_postings_count} of {total_unique} postings "
                    f"({comp_insights.disclosure_percentage}%) disclosed employer salary figures."
                ),
                postings_count=comp_insights.disclosed_postings_count,
                confidence_level=sal_level,
                confidence_explanation=sal_reason,
            )
        )
        suggested_band = (
            f"{comp_insights.middle_50_range} (median {med_fmt}, based on "
            f"{comp_insights.disclosed_postings_count} disclosing postings)"
        )
    else:
        suggested_band = (
            f"Insufficient disclosed salary data (0 of {total_unique} postings disclosed pay)."
        )

    top_tech = skills_insights.top_technical_skills[:5]
    if top_tech:
        lead_skill = top_tech[0]
        sk_level, sk_reason = calibrate_confidence(lead_skill.postings_count, total_unique)
        skill_summary = ", ".join(
            f"{s.skill} ({s.postings_count}, {s.percentage_of_postings}%)" for s in top_tech
        )
        insights.append(
            MarketInsight(
                finding=f"Top requested technical skills are led by {lead_skill.skill}.",
                supporting_evidence=f"Skill frequencies across {total_unique} postings: {skill_summary}.",
                postings_count=lead_skill.postings_count,
                confidence_level=sk_level,
                confidence_explanation=sk_reason,
            )
        )

    priority_skills = [s.skill for s in top_tech]
    if total_unique >= 25 and unique_employers >= 12:
        outlook: Literal["Favourable", "Competitive", "Hard to fill"] = "Competitive"
        outlook_reason = (
            f"{unique_employers} employers are actively competing across {total_unique} open postings for overlapping skill profiles."
        )
    elif total_unique < 8:
        outlook = "Hard to fill"
        outlook_reason = (
            f"Only {total_unique} relevant postings surfaced across {run_notes.search_attempts} search attempt(s), signaling a niche or constrained local market."
        )
    else:
        outlook = "Favourable"
        outlook_reason = (
            f"Moderate competition across {total_unique} postings and {unique_employers} employers allows well-positioned ads to stand out."
        )

    recommendations = Recommendations(
        recommended_job_title=role_label,
        suggested_salary_band=suggested_band,
        priority_skills=priority_skills,
        hiring_recommendations=[
            f"Publish transparent compensation near or above the observed median to stand out ({comp_insights.disclosure_percentage}% of competitors disclose pay).",
            "Lead the job description with the top 3-5 core technical skills rather than an exhaustive wishlist.",
        ],
        data_vs_recommendation_note=(
            "Posting counts, employer counts, percentiles, and skill shares are observed directly from collected postings; title and ad positioning are strategic recommendations."
        ),
    )

    return MarketBrief(
        market_summary=summary,
        market_insights=insights,
        compensation_insights=comp_insights,
        skills_insights=skills_insights,
        recommendations=recommendations,
        hiring_outlook=outlook,
        hiring_outlook_explanation=outlook_reason,
        run_notes=run_notes,
    )


def export_brief_to_json(brief: MarketBrief) -> str:
    """Serialize a validated MarketBrief to formatted, schema-compliant JSON."""
    return brief.model_dump_json(indent=2)


def export_brief_to_markdown(
    brief: MarketBrief,
    demand_analysis: dict[str, Any] | None = None,
) -> str:
    """
    Render a validated MarketBrief into a clean, professional Markdown report
    ready for a Joveo Customer Success Manager to share with a client.
    """
    req = brief.run_notes.original_request
    plan = brief.run_notes.search_plan
    role_title = plan.get("primary_title") or req.get("role") or "Target Role"
    location_title = plan.get("target_location") or req.get("location") or "Target Location"

    lines: list[str] = [
        f"# Talent Market Brief: {role_title} — {location_title}",
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook}` — {brief.hiring_outlook_explanation}",
        "",
        "## 1. Market Summary",
        "",
        brief.market_summary,
        "",
        "## 2. Key Market Insights",
        "",
    ]

    for idx, insight in enumerate(brief.market_insights, start=1):
        lines.extend(
            [
                f"### {idx}. {insight.finding} (`{insight.confidence_level}` Confidence)",
                f"- **Supporting Evidence:** {insight.supporting_evidence}",
                f"- **Supporting Postings:** {insight.postings_count} of {brief.run_notes.postings_analysed}",
                f"- **Confidence Rationale:** {insight.confidence_explanation}",
                "",
            ]
        )

    # Demand & Employer Summary
    lines.extend(
        [
            "## 3. Demand & Employer Participation",
            "",
            f"- **Unique Relevant Postings Analysed:** {brief.run_notes.postings_analysed} "
            f"(from {brief.run_notes.postings_collected} raw postings collected)",
            f"- **Unique Named Employers:** {brief.run_notes.unique_employers}",
        ]
    )

    if demand_analysis:
        recency = demand_analysis.get("recency") or {}
        if recency:
            lines.append(
                f"- **Posting Recency:** {recency.get('last_7_days', 0)} in last 7 days | "
                f"{recency.get('last_14_days', 0)} in last 14 days | "
                f"{recency.get('last_30_days', 0)} in last 30 days"
            )
        top_emps = demand_analysis.get("top_employers") or []
        if top_emps:
            lines.extend(
                [
                    "",
                    "| Top Hiring Employer | Open Postings | Share of Market |",
                    "| :--- | :---: | :---: |",
                ]
            )
            for emp in top_emps[:8]:
                lines.append(
                    f"| {emp['company']} | {emp['postings_count']} | {emp['share_percentage']}% |"
                )

        emp_types = demand_analysis.get("employment_type_distribution") or []
        if emp_types:
            type_summary = " | ".join(
                f"{et['employment_type']}: {et['postings_count']} ({et['share_percentage']}%)"
                for et in emp_types
            )
            lines.extend(["", f"- **Employment Type Distribution:** {type_summary}"])

        locations = demand_analysis.get("location_distribution") or []
        if locations:
            loc_summary = ", ".join(
                f"{loc['location']} ({loc['postings_count']}, {loc['share_percentage']}%)"
                for loc in locations[:6]
            )
            lines.append(f"- **Location Distribution:** {loc_summary}")
    lines.append("")

    # Compensation Section
    comp = brief.compensation_insights
    lines.extend(
        [
            "## 4. Compensation Analysis (Observed Market Data)",
            "",
            f"- **Salary Disclosure Rate:** {comp.disclosure_percentage}% "
            f"({comp.disclosed_postings_count} of {comp.total_postings_count} postings disclosed pay; predicted estimates excluded)",
        ]
    )

    if comp.disclosed_postings_count > 0 and comp.median_salary is not None:
        curr = comp.currency
        lines.extend(
            [
                f"- **Middle 50% Annual Range (25th–75th Percentile):** {comp.middle_50_range}",
                "",
                "| Metric | Annualized Amount |",
                "| :--- | :--- |",
                f"| Minimum Observed | {format_currency_amount(comp.min_salary or 0, curr)} |",
                f"| 25th Percentile (P25) | {format_currency_amount(comp.p25_salary or 0, curr)} |",
                f"| **Median (P50)** | **{format_currency_amount(comp.median_salary, curr)}** |",
                f"| 75th Percentile (P75) | {format_currency_amount(comp.p75_salary or 0, curr)} |",
                f"| Maximum Observed | {format_currency_amount(comp.max_salary or 0, curr)} |",
            ]
        )
    else:
        lines.append(
            "- *No employer-disclosed salaries were present in the collected postings; compensation statistics are omitted rather than estimated.*"
        )

    if comp.normalization_notes:
        lines.append("")
        for note in comp.normalization_notes:
            lines.append(f"- *Normalization Note:* {note}")
    else:
        lines.extend(
            [
                "",
                f"- *Currency & Normalization Disclosure:* Figures are reported in `{comp.currency}` ({comp.period}); "
                "all disclosing postings matched the native reporting currency so no cross-currency static FX conversion was required.",
            ]
        )
    lines.append("")

    # Skills Section
    sk = brief.skills_insights
    lines.extend(["## 5. Skills Demand Analysis", ""])
    if sk.top_technical_skills:
        lines.extend(
            [
                "### Top Requested Technical Skills",
                "",
                "| Skill | Postings Count | % of Postings |",
                "| :--- | :---: | :---: |",
            ]
        )
        for item in sk.top_technical_skills[:10]:
            lines.append(
                f"| {item.skill} | {item.postings_count} | {item.percentage_of_postings}% |"
            )
        lines.append("")
    else:
        lines.extend(["*No technical skills extracted (insufficient posting descriptions).*", ""])

    if sk.top_professional_skills:
        lines.extend(
            [
                "### Top Requested Professional Skills",
                "",
                "| Skill | Postings Count | % of Postings |",
                "| :--- | :---: | :---: |",
            ]
        )
        for item in sk.top_professional_skills[:8]:
            lines.append(
                f"| {item.skill} | {item.postings_count} | {item.percentage_of_postings}% |"
            )
        lines.append("")

    # Recommendations Section
    rec = brief.recommendations
    lines.extend(
        [
            "## 6. Campaign & Job Description Recommendations",
            "",
            f"- **Recommended Job Title:** {rec.recommended_job_title}",
            f"- **Suggested Salary Band:** {rec.suggested_salary_band}",
            f"- **Priority Skills to Lead JD With:** {', '.join(rec.priority_skills) if rec.priority_skills else 'N/A'}",
            "",
            "**Strategic Hiring Recommendations:**",
        ]
    )
    for item in rec.hiring_recommendations:
        lines.append(f"- {item}")
    lines.extend(
        [
            "",
            f"> **Observed Data vs. Recommendation:** {rec.data_vs_recommendation_note}",
            "",
        ]
    )

    # Run Notes Section
    rn = brief.run_notes
    lines.extend(
        [
            "## 7. Run Notes & Provenance",
            "",
            f"- **Original Request:** Role=`{rn.original_request.get('role')}`, "
            f"Location=`{rn.original_request.get('location')}`, "
            f"Currency=`{rn.original_request.get('currency', 'USD')}`",
            f"- **Search Attempts:** {rn.search_attempts} (Broadening Retries Used: {rn.retries_used})",
            f"- **Postings Collected / Unique Analysed:** {rn.postings_collected} raw -> {rn.unique_postings} deduplicated",
        ]
    )

    if rn.clarifying_questions_asked:
        lines.append(f"- **Clarifying Questions Asked:** {'; '.join(rn.clarifying_questions_asked)}")
        lines.append(f"- **Clarification Answers Provided:** {rn.clarification_answers_provided}")

    if rn.search_queries_executed:
        lines.extend(["", "**Search Queries Executed:**"])
        for q in rn.search_queries_executed:
            lines.append(
                f"- Attempt {q.get('attempt', 1)}: `what='{q.get('what')}'`, "
                f"`where='{q.get('where')}'`, `country='{q.get('country')}'`, "
                f"`page={q.get('page', 1)}` -> returned {q.get('returned_count', 0)} postings "
                f"(`status={q.get('status', 'ok')}`)"
            )

    if rn.assumptions:
        lines.extend(["", "**Assumptions:**"])
        for a in rn.assumptions:
            lines.append(f"- {a}")

    if rn.data_limitations:
        lines.extend(["", "**Data Limitations & Caveats:**"])
        for lim in rn.data_limitations:
            lines.append(f"- {lim}")

    if rn.collection_warnings:
        lines.extend(["", "**Collection Warnings:**"])
        for warn in rn.collection_warnings:
            lines.append(f"- {warn}")

    lines.append("")
    return "\n".join(lines)
