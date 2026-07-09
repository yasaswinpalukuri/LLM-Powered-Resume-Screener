"""
agent/tools.py
--------------
LangChain-compatible tools used by the screening agent.

Tools
-----
score_resume        — Score a single resume against a JD; returns ResumeScore.
extract_jd_keywords — Pull required skills / keywords from a JD string.
rank_resumes        — Sort a list of ResumeScore objects and assign ranks.

All tools are plain Python callables wrapped with @tool so they can be
bound to a LangChain agent OR called directly (used by batch_processor).

Retry logic
-----------
score_resume retries ONCE with RETRY_INSTRUCTIONS appended if the first
LLM response fails Pydantic validation.  After two failures it raises
RuntimeError with the raw LLM output attached so the caller can log it.

Model config
------------
Reads from environment variables (with .env fallback via python-dotenv).
Falls back to safe defaults so the module imports cleanly even without
a .env file present.
"""

from __future__ import annotations

import json
import logging
import os
import re

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from agent.prompts import (
    SYSTEM_PROMPT,
    RETRY_INSTRUCTIONS,
    build_score_prompt,
)
from agent.structured_output import (
    ResumeScore,
    RankResult,
    ResumeInput,
    Recommendation,
)

load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model singleton — one instance shared across all tool calls in a process
# ---------------------------------------------------------------------------

def _get_llm() -> ChatOllama:
    """Construct and return a ChatOllama instance from env config."""
    return ChatOllama(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0.0")),
        num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "8192")),
    )


_llm: ChatOllama | None = None


def get_llm() -> ChatOllama:
    """Return the shared LLM instance, creating it on first call."""
    global _llm
    if _llm is None:
        _llm = _get_llm()
    return _llm


# ---------------------------------------------------------------------------
# JSON extraction helper
# ---------------------------------------------------------------------------

def _extract_json(text: str) -> str:
    """
    Extract the first JSON object from *text*.

    Handles three common LLM output patterns:
    1. Pure JSON  (ideal)
    2. JSON wrapped in ```json ... ``` markdown fences
    3. JSON buried inside prose with leading/trailing text

    Returns the raw JSON string (not parsed).
    Raises ValueError if no JSON object is found.
    """
    # Strip markdown fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)

    # Find the outermost { ... } block
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in LLM response:\n{text[:300]}")

    depth = 0
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]

    raise ValueError(f"Unbalanced braces in LLM response:\n{text[:300]}")


# ---------------------------------------------------------------------------
# Core scoring function (not a @tool — called by the @tool wrapper and
# directly by batch_processor to avoid LangChain serialisation overhead)
# ---------------------------------------------------------------------------

def _score_resume_core(
    job_description: str,
    resume_text: str,
    resume_id: str,
    session_id: str = "",
) -> ResumeScore:
    """
    Call the LLM to score one resume; validate and return a ResumeScore.

    Retries once with RETRY_INSTRUCTIONS on JSON/validation failure.

    Parameters
    ----------
    job_description: Full JD text.
    resume_text:     Full resume text (pre-extracted).
    resume_id:       Caller-supplied identifier embedded in the output.
    session_id:      Session identifier embedded in the output.

    Returns
    -------
    ResumeScore — validated Pydantic model.

    Raises
    ------
    RuntimeError — if both attempts fail.
    """
    llm = get_llm()
    user_prompt = build_score_prompt(
        job_description=job_description,
        resume_text=resume_text,
        resume_id=resume_id,
        session_id=session_id,
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    for attempt in (1, 2):
        if attempt == 2:
            logger.warning(
                "Retrying score for resume_id='%s' with explicit JSON instructions.",
                resume_id,
            )
            messages[-1] = HumanMessage(content=user_prompt + RETRY_INSTRUCTIONS)

        try:
            response = llm.invoke(messages)
            raw = response.content if hasattr(response, "content") else str(response)
            json_str = _extract_json(raw)
            data = json.loads(json_str)

            # Ensure resume_id and session_id are always set correctly —
            # the LLM may echo them back with minor changes.
            data["resume_id"] = resume_id
            data["session_id"] = session_id

            # Compute the correct final_score from dimension scores BEFORE
            # model_validate so the cross-validator always passes.
            # The LLM frequently miscalculates the weighted average — we
            # never trust its final_score, always recompute it ourselves.
            dims = data.get("dimensions", {})
            w = {
                "skills_match":         0.30,
                "experience_relevance": 0.25,
                "impact_evidence":      0.20,
                "education_fit":        0.10,
                "keyword_density":      0.10,
                "red_flags":            0.05,
            }
            computed = round(sum(
                dims.get(k, {}).get("score", 0) * weight
                for k, weight in w.items()
            ))
            data["final_score"] = computed

            score = ResumeScore.model_validate(data)

            # Map final_score to the correct recommendation threshold.
            score.recommendation = _score_to_recommendation(score.final_score)

            logger.debug(
                "Scored resume_id='%s' → %d (%s) on attempt %d",
                resume_id, score.final_score, score.recommendation.value, attempt,
            )
            return score

        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            logger.warning(
                "Attempt %d failed for resume_id='%s': %s",
                attempt, resume_id, exc,
            )
            last_exc = exc
            last_raw = raw if "raw" in dir() else "<no response>"

    raise RuntimeError(
        f"Both scoring attempts failed for resume_id='{resume_id}'. "
        f"Last error: {last_exc}. "
        f"Raw LLM output (first 500 chars): {last_raw[:500]}"
    )


def _score_to_recommendation(score: int) -> Recommendation:
    """Map a final score integer to the correct Recommendation enum value."""
    if score >= 80:
        return Recommendation.STRONG_YES
    if score >= 65:
        return Recommendation.YES
    if score >= 45:
        return Recommendation.MAYBE
    return Recommendation.NO


# ---------------------------------------------------------------------------
# LangChain @tool wrappers
# ---------------------------------------------------------------------------

@tool
def score_resume(
    job_description: str,
    resume_text: str,
    resume_id: str,
    session_id: str = "",
) -> dict:
    """
    Score a single resume against a job description.

    Use this tool when you have one resume and one JD and need a
    structured score with dimension-level evidence.

    Parameters
    ----------
    job_description: Full text of the job description.
    resume_text:     Full extracted text of the resume.
    resume_id:       Unique identifier for this resume (e.g. filename).
    session_id:      Session ID to tag the result with.

    Returns
    -------
    dict — serialised ResumeScore (use ResumeScore.model_validate() to
           reconstruct the Pydantic model if needed).
    """
    result = _score_resume_core(
        job_description=job_description,
        resume_text=resume_text,
        resume_id=resume_id,
        session_id=session_id,
    )
    return result.model_dump()


@tool
def extract_jd_keywords(job_description: str) -> list[str]:
    """
    Extract required technical skills and keywords from a job description.

    Use this tool when you need a flat list of the key terms the JD
    requires, without running a full resume score.

    Parameters
    ----------
    job_description: Full text of the job description.

    Returns
    -------
    list[str] — deduplicated list of keywords, lowercased.
    """
    llm = get_llm()
    prompt = f"""\
Extract all required and preferred technical skills, tools, frameworks,
and certifications from this job description.

Return ONLY a JSON array of strings — no markdown, no explanation.
Example: ["python", "dbt", "snowflake", "airflow", "sql"]

=== JOB DESCRIPTION ===
{job_description.strip()}

=== JSON ARRAY ==="""

    response = llm.invoke([HumanMessage(content=prompt)])
    raw = response.content if hasattr(response, "content") else str(response)

    # Extract array from response
    array_match = re.search(r"\[.*?\]", raw, re.DOTALL)
    if not array_match:
        logger.warning("Could not extract keyword array from LLM response.")
        return []

    try:
        keywords = json.loads(array_match.group(0))
        return list({kw.lower().strip() for kw in keywords if isinstance(kw, str)})
    except json.JSONDecodeError:
        logger.warning("Failed to parse keyword array: %s", raw[:200])
        return []


@tool
def rank_resumes(scores_json: str) -> dict:
    """
    Rank a list of ResumeScore objects by final_score descending.

    Use this tool after scoring a batch of resumes to get an ordered
    ranking with rank positions assigned.

    Parameters
    ----------
    scores_json: JSON string — a list of serialised ResumeScore dicts.
                 Example: '[{"candidate_name": "...", "final_score": 72, ...}]'

    Returns
    -------
    dict — serialised RankResult with scores sorted and ranks assigned.
    """
    try:
        raw_list = json.loads(scores_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"scores_json is not valid JSON: {exc}") from exc

    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError("scores_json must be a non-empty JSON array.")

    score_objects = [ResumeScore.model_validate(item) for item in raw_list]

    session_id = score_objects[0].session_id if score_objects else ""
    result = RankResult(
        scores=score_objects,
        total=len(score_objects),
        session_id=session_id,
    )
    return result.model_dump()


# ---------------------------------------------------------------------------
# Convenience: score a ResumeInput directly (used by batch_processor)
# ---------------------------------------------------------------------------

def score_resume_input(
    resume_input: ResumeInput,
    job_description: str,
    session_id: str = "",
) -> ResumeScore:
    """
    Score a ResumeInput dataclass directly.

    This bypasses the @tool serialisation layer and is used by
    batch_processor.py for parallel scoring.

    Parameters
    ----------
    resume_input:    ResumeInput with id and text fields.
    job_description: Full JD text.
    session_id:      Session identifier.

    Returns
    -------
    ResumeScore — validated Pydantic model.
    """
    return _score_resume_core(
        job_description=job_description,
        resume_text=resume_input.text,
        resume_id=resume_input.id,
        session_id=session_id,
    )
