"""
Batched LLM skill extraction, canonical alias normalization, and per-posting
skill frequency aggregation.

Key Engineering Guarantees:
1. Postings are processed in configurable batches (default `batch_size = 40`) so
   datasets with >200 postings never exceed the LLM context window.
2. Spelling variations and abbreviations (e.g., 'Postgres'/'Postgre' -> 'PostgreSQL',
   'JS' -> 'JavaScript', 'Node' -> 'Node.js') are merged via a canonical alias map.
3. Every canonical skill is stored in a per-posting `set` keyed by `job_id`, so a
   skill mentioned 8 times in one job description is counted AT MOST ONCE for that posting.
4. If an individual LLM batch call fails, we record the error transparently and
   apply a deterministic word-boundary keyword fallback on that batch so postings
   are never silently discarded.
"""

from collections import Counter
import re
from typing import Any
from langchain_core.messages import HumanMessage, SystemMessage

from app.agent.schemas import BatchSkillsExtractionResult

# Canonical alias table mapping lowercase stripped tokens -> canonical display name.
CANONICAL_SKILL_ALIASES: dict[str, str] = {
    # Programming languages
    "python": "Python",
    "py": "Python",
    "python3": "Python",
    "python 3": "Python",
    "java": "Java",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "ecmascript": "JavaScript",
    "es6": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "sql": "SQL",
    "t-sql": "SQL",
    "tsql": "SQL",
    "pl/sql": "SQL",
    "plsql": "SQL",
    "c#": "C#",
    "csharp": "C#",
    "c sharp": "C#",
    "c++": "C++",
    "cpp": "C++",
    "go": "Go",
    "golang": "Go",
    "r": "R",
    "r programming": "R",
    "scala": "Scala",
    "rust": "Rust",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "php": "PHP",
    "ruby": "Ruby",
    "bash": "Bash / Shell",
    "shell scripting": "Bash / Shell",
    # Databases & data warehouses
    "postgres": "PostgreSQL",
    "postgre": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mongodb": "MongoDB",
    "mongo": "MongoDB",
    "redis": "Redis",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "google bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "amazon redshift": "Amazon Redshift",
    "databricks": "Databricks",
    "elasticsearch": "Elasticsearch",
    # Web & backend frameworks
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "react js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "node js": "Node.js",
    "fastapi": "FastAPI",
    "fast api": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "spring": "Spring Boot",
    "spring boot": "Spring Boot",
    "springboot": "Spring Boot",
    "angular": "Angular",
    "angularjs": "Angular",
    "vue": "Vue.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "next.js": "Next.js",
    "nextjs": "Next.js",
    "graphql": "GraphQL",
    "rest": "REST APIs",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "restful api": "REST APIs",
    "restful apis": "REST APIs",
    "microservices": "Microservices",
    # Cloud, DevOps & infrastructure
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "gcp": "Google Cloud (GCP)",
    "google cloud": "Google Cloud (GCP)",
    "google cloud platform": "Google Cloud (GCP)",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ci cd": "CI/CD",
    "git": "Git",
    "github": "Git",
    "jenkins": "Jenkins",
    "linux": "Linux",
    # Data, BI, Analytics & AI/ML
    "data analysis": "Data Analysis",
    "data analytics": "Data Analysis",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "artificial intelligence": "Artificial Intelligence",
    "ai": "Artificial Intelligence",
    "business intelligence": "Business Intelligence",
    "bi": "Business Intelligence",
    "deep learning": "Deep Learning",
    "nlp": "Natural Language Processing",
    "natural language processing": "Natural Language Processing",
    "llm": "LLMs / Generative AI",
    "llms": "LLMs / Generative AI",
    "generative ai": "LLMs / Generative AI",
    "genai": "LLMs / Generative AI",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "sklearn": "scikit-learn",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "spark": "Apache Spark",
    "apache spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "kafka": "Apache Kafka",
    "apache kafka": "Apache Kafka",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "etl": "ETL / Data Pipelines",
    "data pipelines": "ETL / Data Pipelines",
    "tableau": "Tableau",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "ms power bi": "Power BI",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "looker": "Looker",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    # Professional / cross-functional skills
    "communication": "Communication",
    "communication skills": "Communication",
    "written communication": "Communication",
    "verbal communication": "Communication",
    "problem solving": "Problem Solving",
    "problem-solving": "Problem Solving",
    "analytical thinking": "Problem Solving",
    "stakeholder management": "Stakeholder Management",
    "teamwork": "Collaboration & Teamwork",
    "collaboration": "Collaboration & Teamwork",
    "cross-functional collaboration": "Collaboration & Teamwork",
    "cross functional collaboration": "Collaboration & Teamwork",
    "leadership": "Leadership",
    "mentoring": "Leadership",
    "project management": "Project Management",
    "agile": "Agile / Scrum",
    "scrum": "Agile / Scrum",
    "agile/scrum": "Agile / Scrum",
    "attention to detail": "Attention to Detail",
    "time management": "Time Management",
    "critical thinking": "Critical Thinking",
    "presentation skills": "Presentation & Storytelling",
    "data storytelling": "Presentation & Storytelling",
}

KNOWN_PROFESSIONAL_CANONICAL_SKILLS: set[str] = {
    "Communication",
    "Problem Solving",
    "Stakeholder Management",
    "Collaboration & Teamwork",
    "Leadership",
    "Project Management",
    "Agile / Scrum",
    "Attention to Detail",
    "Time Management",
    "Critical Thinking",
    "Presentation & Storytelling",
}

# Pre-compiled word-boundary regexes used ONLY when an LLM batch fails or is unavailable
_FALLBACK_KEYWORD_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", re.IGNORECASE),
        canonical,
        "professional" if canonical in KNOWN_PROFESSIONAL_CANONICAL_SKILLS else "technical",
    )
    for alias, canonical in sorted(CANONICAL_SKILL_ALIASES.items(), key=lambda kv: -len(kv[0]))
    if len(alias) >= 2
]

SKILLS_BATCH_SYSTEM_PROMPT = """You are a recruitment skills extraction specialist.
Given a batch of real job postings (each identified by `job_id`, `title`, and `description`), extract the specific skills requested in each posting.

RULES:
1. Separate skills into:
   - `technical_skills`: programming languages, databases, cloud platforms, software tools, frameworks, domain certifications, or hard engineering/analytical methods.
   - `professional_skills`: interpersonal, communication, leadership, stakeholder management, or workflow skills (such as Communication, Problem Solving, Stakeholder Management, Agile).
2. Only extract skills actually mentioned or clearly required in that posting's title or description. Never guess skills that are not in the text.
3. Preserve each posting's exact `job_id`.
4. List each skill at most once per posting.
"""


def canonicalize_skill(raw_skill: str | None) -> str | None:
    """
    Normalize a raw skill string by trimming punctuation and mapping known
    spelling variants (e.g., 'Postgres' -> 'PostgreSQL', 'JS' -> 'JavaScript').
    """
    if not raw_skill:
        return None
    cleaned = raw_skill.strip().strip(".,;:()[]{}\"'")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if len(cleaned) < 1 or len(cleaned) > 60:
        return None

    lookup_key = cleaned.lower()
    if lookup_key in CANONICAL_SKILL_ALIASES:
        return CANONICAL_SKILL_ALIASES[lookup_key]

    # Single-character non-mapped noise (other than 'R' or 'C' handled explicitly)
    if len(cleaned) == 1 and cleaned.upper() != "C":
        return None
    if cleaned.upper() == "C":
        return "C"

    # Preserve clean casing if already capitalized (e.g., 'AutoCAD', 'SOLIDWORKS', 'GraphQL'),
    # otherwise title-case lowercase phrases.
    if cleaned == cleaned.lower():
        return cleaned.title()
    return cleaned


def _extract_skills_fallback_for_job(job: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Deterministic word-boundary fallback used ONLY when an LLM batch fails."""
    text = f"{job.get('title') or ''} {job.get('description') or ''}"
    tech: set[str] = set()
    prof: set[str] = set()
    for pattern, canonical, category in _FALLBACK_KEYWORD_PATTERNS:
        if pattern.search(text):
            if category == "professional":
                prof.add(canonical)
            else:
                tech.add(canonical)
    return tech, prof


def split_into_batches(items: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    """Split a list of postings into sequential batches of at most `batch_size` items."""
    safe_size = max(1, batch_size)
    return [items[i : i + safe_size] for i in range(0, len(items), safe_size)]


def _format_batch_prompt(batch: list[dict[str, Any]]) -> str:
    """Format a compact batch of job postings bounded per description to protect context window."""
    lines: list[str] = ["Extract technical and professional skills for each posting below:\n"]
    for job in batch:
        jid = str(job.get("job_id") or "")
        title = str(job.get("title") or "Untitled Role")
        # Truncate ultra-long descriptions to 1,200 chars so 40 postings stay well inside context limits
        desc = str(job.get("description") or "")[:1200]
        lines.append(f"[job_id={jid}] Title: {title}\nDescription: {desc}\n---")
    return "\n".join(lines)


def analyze_skills_in_batches(
    unique_jobs: list[dict[str, Any]],
    llm: Any | None = None,
    batch_size: int = 40,
    top_n: int = 15,
) -> dict[str, Any]:
    """
    Extract, canonicalize, deduplicate per posting, and aggregate skills across
    all unique job postings using safe batching (supports >200 postings).
    """
    total_postings = len(unique_jobs)
    if total_postings == 0:
        return {
            "total_postings_analysed": 0,
            "batch_size": batch_size,
            "batches_processed": 0,
            "failed_batches_count": 0,
            "batch_errors": [],
            "top_technical_skills": [],
            "top_professional_skills": [],
            "all_skills": [],
            "total_unique_skills_detected": 0,
            "technical_skill_mentions": 0,
            "professional_skill_mentions": 0,
        }

    batches = split_into_batches(unique_jobs, batch_size=batch_size)

    # Per-posting skill sets guarantee each skill is counted AT MOST ONCE per job_id
    tech_by_job: dict[str, set[str]] = {}
    prof_by_job: dict[str, set[str]] = {}
    for idx, job in enumerate(unique_jobs):
        jid = str(job.get("job_id") or f"idx-{idx}")
        tech_by_job[jid] = set()
        prof_by_job[jid] = set()

    batch_errors: list[str] = []
    failed_batches = 0

    structured_llm = (
        llm.with_structured_output(BatchSkillsExtractionResult) if llm is not None else None
    )

    for batch_idx, batch in enumerate(batches, start=1):
        batch_id_map: dict[str, dict[str, Any]] = {}
        for idx_in_batch, job in enumerate(batch):
            jid = str(job.get("job_id") or f"batch-{batch_idx}-{idx_in_batch}")
            batch_id_map[jid] = job
            tech_by_job.setdefault(jid, set())
            prof_by_job.setdefault(jid, set())

        if structured_llm is None:
            # No LLM provided: run deterministic fallback cleanly across the batch
            for jid, job in batch_id_map.items():
                fb_tech, fb_prof = _extract_skills_fallback_for_job(job)
                tech_by_job[jid].update(fb_tech)
                prof_by_job[jid].update(fb_prof - tech_by_job[jid])
            continue

        try:
            messages = [
                SystemMessage(content=SKILLS_BATCH_SYSTEM_PROMPT),
                HumanMessage(content=_format_batch_prompt(batch)),
            ]
            extraction = structured_llm.invoke(messages)
            if not isinstance(extraction, BatchSkillsExtractionResult):
                extraction = BatchSkillsExtractionResult.model_validate(extraction)

            seen_in_llm_response: set[str] = set()
            for item in extraction.postings:
                jid = str(item.job_id).strip()
                if jid not in batch_id_map:
                    continue
                seen_in_llm_response.add(jid)

                for raw_sk in item.technical_skills:
                    canon = canonicalize_skill(raw_sk)
                    if not canon:
                        continue
                    if canon in KNOWN_PROFESSIONAL_CANONICAL_SKILLS:
                        prof_by_job[jid].add(canon)
                    else:
                        tech_by_job[jid].add(canon)

                for raw_sk in item.professional_skills:
                    canon = canonicalize_skill(raw_sk)
                    if not canon or canon in tech_by_job[jid]:
                        continue
                    prof_by_job[jid].add(canon)

            # For any posting in this batch that the LLM accidentally omitted in its list,
            # supplement with keyword fallback so no posting is silently dropped!
            for jid, job in batch_id_map.items():
                if jid not in seen_in_llm_response:
                    fb_tech, fb_prof = _extract_skills_fallback_for_job(job)
                    tech_by_job[jid].update(fb_tech)
                    prof_by_job[jid].update(fb_prof - tech_by_job[jid])

        except Exception as exc:  # noqa: BLE001 - isolate individual batch failure
            failed_batches += 1
            batch_errors.append(
                f"Skills batch {batch_idx}/{len(batches)} ({len(batch)} postings) encountered "
                f"{exc.__class__.__name__}: {exc}. Applied deterministic keyword fallback so no postings were lost."
            )
            for jid, job in batch_id_map.items():
                fb_tech, fb_prof = _extract_skills_fallback_for_job(job)
                tech_by_job[jid].update(fb_tech)
                prof_by_job[jid].update(fb_prof - tech_by_job[jid])

    # Aggregate per-posting deduplicated sets into exact market frequencies
    tech_counter: Counter[str] = Counter()
    prof_counter: Counter[str] = Counter()

    for jid, skills_set in tech_by_job.items():
        # Ensure zero overlap between technical and professional sets on the same job
        prof_by_job[jid].difference_update(skills_set)
        for sk in skills_set:
            tech_counter[sk] += 1

    for skills_set in prof_by_job.values():
        for sk in skills_set:
            prof_counter[sk] += 1

    top_technical = [
        {
            "skill": sk,
            "category": "technical",
            "postings_count": count,
            "percentage_of_postings": round((count / total_postings) * 100.0, 1),
        }
        for sk, count in tech_counter.most_common(top_n)
    ]

    top_professional = [
        {
            "skill": sk,
            "category": "professional",
            "postings_count": count,
            "percentage_of_postings": round((count / total_postings) * 100.0, 1),
        }
        for sk, count in prof_counter.most_common(top_n)
    ]

    combined_all = sorted(
        top_technical + top_professional,
        key=lambda item: (-item["postings_count"], item["skill"]),
    )[:top_n]

    return {
        "total_postings_analysed": total_postings,
        "batch_size": batch_size,
        "batches_processed": len(batches),
        "failed_batches_count": failed_batches,
        "batch_errors": batch_errors,
        "top_technical_skills": top_technical,
        "top_professional_skills": top_professional,
        "all_skills": combined_all,
        "total_unique_skills_detected": len(tech_counter) + len(prof_counter),
        "technical_skill_mentions": sum(tech_counter.values()),
        "professional_skill_mentions": sum(prof_counter.values()),
    }
