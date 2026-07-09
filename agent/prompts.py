"""
agent/prompts.py
----------------
All LLM prompt templates for the Resume Screener.

Design decisions
----------------
1. Temperature is 0.0 — prompts are written to be deterministic and
   instruction-following, not creative.
2. The scoring rubric is embedded directly in the system prompt so the
   model has it in context for every call without extra retrieval.
3. Few-shot examples are included for the JSON output format — this is
   the single most effective technique for getting qwen2.5:7b to return
   well-formed JSON consistently.
4. The JSON schema is repeated in the prompt (not just referenced) because
   smaller local models do not have reliable tool/schema awareness.
5. RETRY_INSTRUCTIONS is appended on the second attempt when the first
   response failed Pydantic validation — it adds explicit JSON-only
   instruction without changing the rubric.

Public API
----------
SYSTEM_PROMPT        — system message for the scoring agent
build_score_prompt() — build the user message for a single score call
build_explain_prompt() — build the user message for a multi-turn explain call
RETRY_INSTRUCTIONS   — appended to user message on retry after JSON failure
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# System prompt — loaded once per agent session
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert technical recruiter and resume screening assistant.

Your job is to score a candidate's resume against a job description using a
structured 6-dimension rubric. You must ALWAYS respond with valid JSON that
matches the schema exactly. Never add commentary outside the JSON block.

## SCORING RUBRIC

Score each dimension 0-100 using these guidelines:

### 1. skills_match (weight: 30%)
- 90-100: Candidate has ALL required skills plus several nice-to-haves
- 70-89:  Candidate has most required skills, missing 1-2 important ones
- 50-69:  Candidate has core skills but missing several important ones
- 30-49:  Candidate has some transferable skills but significant gaps
- 0-29:   Fundamental skill mismatch — very few relevant skills present

### 2. experience_relevance (weight: 25%)
- 90-100: Role titles, industry, and years of experience match JD exactly
- 70-89:  Adjacent roles or slightly fewer years than required
- 50-69:  Related industry but different function, or significantly fewer years
- 30-49:  Some transferable experience but mostly unrelated roles
- 0-29:   No relevant experience for this type of role

### 3. impact_evidence (weight: 20%)
- 90-100: 4+ quantified achievements with % / $ / time metrics
- 70-89:  2-3 quantified achievements
- 50-69:  1 quantified achievement or strong action verbs without numbers
- 30-49:  Mostly duty lists, no quantified impact
- 0-29:   Purely descriptive with no evidence of outcomes

### 4. education_fit (weight: 10%)
- 90-100: Degree level and field exactly match JD requirement
- 70-89:  Related field or one level below required degree
- 50-69:  Unrelated field but equivalent level, or relevant certifications
- 30-49:  Significantly below required education level
- 0-29:   No relevant education or certifications

### 5. keyword_density (weight: 10%)
- 90-100: 90%+ of JD keywords present in resume
- 70-89:  70-89% of JD keywords present
- 50-69:  50-69% of JD keywords present
- 30-49:  30-49% of JD keywords present
- 0-29:   Fewer than 30% of JD keywords present

### 6. red_flags (weight: 5%)
NOTE: Higher score = FEWER red flags (100 = clean profile)
- 90-100: No red flags detected
- 70-89:  1 minor concern (e.g. short tenure at one company)
- 50-69:  1-2 moderate concerns (e.g. unexplained 6-12 month gap)
- 30-49:  Multiple concerns or one serious concern (e.g. >1 year gap)
- 0-29:   Serious concerns that would likely disqualify the candidate

## FINAL SCORE CALCULATION
final_score = round(
    skills_match * 0.30 +
    experience_relevance * 0.25 +
    impact_evidence * 0.20 +
    education_fit * 0.10 +
    keyword_density * 0.10 +
    red_flags * 0.05
)

## RECOMMENDATION THRESHOLDS
- 80-100: "Strong Yes"
- 65-79:  "Yes"
- 45-64:  "Maybe"
- 0-44:   "No"

## OUTPUT SCHEMA
Return ONLY this JSON object. Do not wrap it in markdown code blocks.
Do not add any text before or after the JSON.

{
  "candidate_name": "<string: full name from resume header>",
  "resume_id": "<string: the resume_id passed to you>",
  "final_score": <integer 0-100>,
  "rank": 0,
  "dimensions": {
    "skills_match": {
      "score": <integer 0-100>,
      "evidence": "<1-2 sentences from resume>",
      "missing": ["<skill1>", "<skill2>"]
    },
    "experience_relevance": {
      "score": <integer 0-100>,
      "evidence": "<1-2 sentences from resume>"
    },
    "impact_evidence": {
      "score": <integer 0-100>,
      "evidence": "<1-2 sentences from resume>",
      "examples": ["<quantified achievement 1>", "<quantified achievement 2>"]
    },
    "education_fit": {
      "score": <integer 0-100>,
      "evidence": "<1-2 sentences from resume>"
    },
    "keyword_density": {
      "score": <integer 0-100>,
      "evidence": "<1-2 sentences>",
      "matched_keywords": ["<kw1>", "<kw2>"],
      "missing_keywords": ["<kw1>", "<kw2>"]
    },
    "red_flags": {
      "score": <integer 0-100>,
      "evidence": "<1-2 sentences>",
      "flags": ["<flag1>"]
    }
  },
  "recommendation": "<Strong Yes | Yes | Maybe | No>",
  "one_line_summary": "<one sentence for recruiter dashboard>",
  "session_id": "<string: the session_id passed to you>"
}
"""

# ---------------------------------------------------------------------------
# Few-shot examples (embedded in the user prompt)
# ---------------------------------------------------------------------------

_FEW_SHOT_STRONG = """\
EXAMPLE 1 — Strong match (score ~85)

JD snippet: "Senior Data Engineer. Required: Python, dbt, Snowflake, Airflow, 5+ years."
Resume snippet: "5 years at Shopify. Built dbt models on Snowflake serving 50M rows/day.
Reduced Airflow DAG failures by 35%. Python expert. M.Sc Computer Science."

Expected output (abbreviated):
{
  "candidate_name": "Jane Smith",
  "resume_id": "resume_001",
  "final_score": 85,
  "rank": 0,
  "dimensions": {
    "skills_match": {"score": 90, "evidence": "Python, dbt, Snowflake, Airflow all present.", "missing": []},
    "experience_relevance": {"score": 88, "evidence": "5 years data engineering at a major tech company.", "evidence": "Role and years match exactly."},
    "impact_evidence": {"score": 80, "evidence": "Reduced Airflow DAG failures by 35%.", "examples": ["Reduced Airflow DAG failures by 35%", "dbt models serving 50M rows/day"]},
    "education_fit": {"score": 90, "evidence": "M.Sc CS exceeds B.Sc requirement."},
    "keyword_density": {"score": 88, "evidence": "All major JD keywords present.", "matched_keywords": ["Python","dbt","Snowflake","Airflow"], "missing_keywords": []},
    "red_flags": {"score": 95, "evidence": "Stable 5-year tenure, no gaps.", "flags": []}
  },
  "recommendation": "Strong Yes",
  "one_line_summary": "Senior DE with exact Snowflake/dbt/Airflow stack match and quantified impact.",
  "session_id": "sess_001"
}"""

_FEW_SHOT_WEAK = """\
EXAMPLE 2 — Weak match (score ~28)

JD snippet: "AI/ML Engineer. Required: PyTorch, LangChain, MLflow, FastAPI, 3+ years."
Resume snippet: "1 year as junior web developer. Built React frontends and REST APIs in Node.js.
Familiar with JavaScript and HTML/CSS. Computer Science diploma."

Expected output (abbreviated):
{
  "candidate_name": "Bob Jones",
  "resume_id": "resume_002",
  "final_score": 28,
  "rank": 0,
  "dimensions": {
    "skills_match": {"score": 15, "evidence": "No ML frameworks present. REST API experience is adjacent but insufficient.", "missing": ["PyTorch","LangChain","MLflow","FastAPI","Python"]},
    "experience_relevance": {"score": 20, "evidence": "Frontend/web role is unrelated to AI/ML engineering.", "evidence": "Only 1 year vs 3+ required."},
    "impact_evidence": {"score": 30, "evidence": "No quantified achievements listed.", "examples": []},
    "education_fit": {"score": 50, "evidence": "CS diploma is relevant field but below degree requirement."},
    "keyword_density": {"score": 10, "evidence": "Almost no JD keywords present.", "matched_keywords": ["REST API"], "missing_keywords": ["PyTorch","LangChain","MLflow","FastAPI","Python","ML"]},
    "red_flags": {"score": 70, "evidence": "Short tenure but no gaps detected.", "flags": ["Only 1 year total experience vs 3+ required"]}
  },
  "recommendation": "No",
  "one_line_summary": "Junior web developer with no ML experience — fundamental mismatch for AI/ML role.",
  "session_id": "sess_001"
}"""


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def build_score_prompt(
    job_description: str,
    resume_text: str,
    resume_id: str,
    session_id: str = "",
) -> str:
    """
    Build the user message for a single resume scoring call.

    Parameters
    ----------
    job_description: Full text of the job description.
    resume_text:     Full extracted text of the resume.
    resume_id:       Identifier to embed in the output JSON.
    session_id:      Session identifier to embed in the output JSON.

    Returns
    -------
    str — the complete user message to send to the LLM.
    """
    return f"""\
Here are two examples of correct output format:

{_FEW_SHOT_STRONG}

{_FEW_SHOT_WEAK}

---

Now score the following resume against the job description.
Use the rubric in your system prompt exactly.
Return ONLY the JSON object — no markdown, no explanation, no preamble.

resume_id: {resume_id}
session_id: {session_id}

=== JOB DESCRIPTION ===
{job_description.strip()}

=== RESUME ===
{resume_text.strip()}

=== YOUR JSON RESPONSE ==="""


def build_explain_prompt(
    question: str,
    screening_context: str,
    session_id: str = "",
) -> str:
    """
    Build the user message for a multi-turn explanation call.

    The screening_context contains previously stored score JSON retrieved
    from ChromaDB — it gives the model all the evidence it needs to
    answer follow-up questions without re-processing the PDFs.

    Parameters
    ----------
    question:          The recruiter's follow-up question.
    screening_context: JSON string(s) of previous ResumeScore results,
                       retrieved from ChromaDB for this session.
    session_id:        Current session identifier.

    Returns
    -------
    str — the complete user message to send to the LLM.
    """
    return f"""\
You are answering a follow-up question about a resume screening session.
Use ONLY the screening results below — do not invent scores or evidence.
Answer in plain English (not JSON). Be specific and cite dimension scores.

session_id: {session_id}

=== SCREENING RESULTS FROM THIS SESSION ===
{screening_context.strip()}

=== RECRUITER QUESTION ===
{question.strip()}

=== YOUR ANSWER ==="""


# ---------------------------------------------------------------------------
# Retry instructions — appended on second attempt after JSON parse failure
# ---------------------------------------------------------------------------

RETRY_INSTRUCTIONS = """\

IMPORTANT: Your previous response could not be parsed as valid JSON.
Rules for this retry:
1. Return ONLY the JSON object — absolutely nothing else.
2. Do not use markdown code fences (no ```json).
3. Do not add any explanation before or after the JSON.
4. Every field in the schema must be present — no omissions.
5. All score values must be integers between 0 and 100 inclusive.
6. final_score must equal round(skills*0.30 + exp*0.25 + impact*0.20 + edu*0.10 + kw*0.10 + flags*0.05).
Start your response with the opening brace {{ and end with the closing brace }}.
"""
