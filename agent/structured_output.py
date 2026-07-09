"""
agent/structured_output.py
--------------------------
Pydantic v2 models for the LLM resume scoring schema.

Every score produced by the screener is validated against these models
before being returned to the caller.  If the LLM output is malformed,
the caller catches ValidationError and retries with an explicit JSON
formatting instruction.

Public API
----------
DimensionScore          — base model shared by all six scoring dimensions
SkillsMatchScore        — skills_match dimension (adds `missing` list)
ExperienceScore         — experience_relevance dimension
ImpactScore             — impact_evidence dimension (adds `examples` list)
EducationScore          — education_fit dimension
KeywordScore            — keyword_density dimension (adds keyword lists)
RedFlagScore            — red_flags dimension (adds `flags` list)
ResumeScore             — top-level model; one instance per resume scored
RankResult              — wraps a ranked list of ResumeScore objects
ScoreRequest            — FastAPI request body for POST /score
RankRequest             — FastAPI request body for POST /rank
ExplainRequest          — FastAPI request body for GET /explain/{id}

Weights
-------
Defined once here as DIMENSION_WEIGHTS and imported everywhere else so
there is a single source of truth.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DIMENSION_WEIGHTS: dict[str, float] = {
    "skills_match":         0.30,
    "experience_relevance": 0.25,
    "impact_evidence":      0.20,
    "education_fit":        0.10,
    "keyword_density":      0.10,
    "red_flags":            0.05,
}

assert abs(sum(DIMENSION_WEIGHTS.values()) - 1.0) < 1e-9, \
    "DIMENSION_WEIGHTS must sum to 1.0"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Recommendation(str, Enum):
    """Hiring recommendation produced by the screener."""
    STRONG_YES = "Strong Yes"
    YES        = "Yes"
    MAYBE      = "Maybe"
    NO         = "No"


# ---------------------------------------------------------------------------
# Score type alias — an integer 0-100
# ---------------------------------------------------------------------------

Score = Annotated[int, Field(ge=0, le=100)]


# ---------------------------------------------------------------------------
# Dimension models
# ---------------------------------------------------------------------------

class DimensionScore(BaseModel):
    """
    Base model for a single scoring dimension.

    Attributes
    ----------
    score:    Integer 0-100 for this dimension.
    evidence: One or two sentences from the resume that justify the score.
              Must be non-empty.
    """

    score:    Score
    evidence: str = Field(min_length=1)


class SkillsMatchScore(DimensionScore):
    """
    Skills match dimension (weight: 30%).

    Attributes
    ----------
    missing:  Skills listed in the JD that were NOT found in the resume.
              Empty list is valid (perfect match).
    """

    missing: list[str] = Field(default_factory=list)


class ExperienceScore(DimensionScore):
    """Experience relevance dimension (weight: 25%)."""
    pass


class ImpactScore(DimensionScore):
    """
    Impact evidence dimension (weight: 20%).

    Attributes
    ----------
    examples: Up to 5 quantified achievements pulled verbatim from the
              resume (e.g. "Reduced pipeline latency by 40%").
              Empty list means no quantified impact was found.
    """

    examples: list[str] = Field(default_factory=list, max_length=5)


class EducationScore(DimensionScore):
    """Education fit dimension (weight: 10%)."""
    pass


class KeywordScore(DimensionScore):
    """
    Keyword density dimension (weight: 10%).

    Attributes
    ----------
    matched_keywords: JD keywords found in the resume.
    missing_keywords: JD keywords absent from the resume.
    """

    matched_keywords: list[str] = Field(default_factory=list)
    missing_keywords: list[str] = Field(default_factory=list)


class RedFlagScore(DimensionScore):
    """
    Red flags dimension (weight: 5%).

    A HIGH score here means FEW red flags (the scale is inverted in
    the prompt — 100 = clean profile, 0 = many red flags).

    Attributes
    ----------
    flags:  List of detected red-flag strings, e.g.
            ["3-year employment gap (2019-2022)",
             "4 jobs in 2 years"].
            Empty list means no red flags detected.
    """

    flags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Top-level score model
# ---------------------------------------------------------------------------

class Dimensions(BaseModel):
    """Container for all six dimension scores."""

    skills_match:         SkillsMatchScore
    experience_relevance: ExperienceScore
    impact_evidence:      ImpactScore
    education_fit:        EducationScore
    keyword_density:      KeywordScore
    red_flags:            RedFlagScore


class ResumeScore(BaseModel):
    """
    Complete scoring result for one resume against one job description.

    Attributes
    ----------
    candidate_name:  Extracted from the resume header.  Falls back to
                     the resume filename if the name cannot be parsed.
    resume_id:       Caller-supplied identifier (filename or UUID).
    final_score:     Weighted average of all six dimensions (0-100).
                     Computed by the LLM and validated here — must be
                     within ±2 of the Python-computed weighted average.
    rank:            Position in a batch ranking (1 = best). Set to 0
                     for single-resume /score calls (unranked).
    dimensions:      All six dimension scores.
    recommendation:  One of: "Strong Yes" | "Yes" | "Maybe" | "No".
    one_line_summary: One sentence suitable for a recruiter dashboard.
    session_id:      Screening session this result belongs to.
    """

    candidate_name:  str   = Field(min_length=1)
    resume_id:       str   = Field(min_length=1)
    final_score:     Score
    rank:            int   = Field(default=0, ge=0)
    dimensions:      Dimensions
    recommendation:  Recommendation
    one_line_summary: str  = Field(min_length=10)
    session_id:      str   = Field(default="")

    @model_validator(mode="after")
    def validate_final_score(self) -> "ResumeScore":
        """
        Cross-validate final_score against the weighted dimension average.

        Allows ±2 tolerance to account for LLM rounding.
        Raises ValueError if the discrepancy exceeds that threshold.
        """
        d = self.dimensions
        computed = (
            d.skills_match.score         * DIMENSION_WEIGHTS["skills_match"]
            + d.experience_relevance.score * DIMENSION_WEIGHTS["experience_relevance"]
            + d.impact_evidence.score      * DIMENSION_WEIGHTS["impact_evidence"]
            + d.education_fit.score        * DIMENSION_WEIGHTS["education_fit"]
            + d.keyword_density.score      * DIMENSION_WEIGHTS["keyword_density"]
            + d.red_flags.score            * DIMENSION_WEIGHTS["red_flags"]
        )
        computed_int = round(computed)
        if abs(self.final_score - computed_int) > 2:
            raise ValueError(
                f"final_score {self.final_score} deviates from weighted "
                f"average {computed_int} by more than 2 points. "
                f"Check dimension scores: "
                f"skills={d.skills_match.score}, "
                f"exp={d.experience_relevance.score}, "
                f"impact={d.impact_evidence.score}, "
                f"edu={d.education_fit.score}, "
                f"kw={d.keyword_density.score}, "
                f"flags={d.red_flags.score}."
            )
        return self

    def compute_final_score(self) -> int:
        """
        Recompute and return the correct weighted final score.

        Use this to override the LLM-supplied final_score after
        validation, ensuring the stored value is always exact.
        """
        d = self.dimensions
        return round(
            d.skills_match.score         * DIMENSION_WEIGHTS["skills_match"]
            + d.experience_relevance.score * DIMENSION_WEIGHTS["experience_relevance"]
            + d.impact_evidence.score      * DIMENSION_WEIGHTS["impact_evidence"]
            + d.education_fit.score        * DIMENSION_WEIGHTS["education_fit"]
            + d.keyword_density.score      * DIMENSION_WEIGHTS["keyword_density"]
            + d.red_flags.score            * DIMENSION_WEIGHTS["red_flags"]
        )


# ---------------------------------------------------------------------------
# Batch ranking model
# ---------------------------------------------------------------------------

class RankResult(BaseModel):
    """
    Ranked list of ResumeScore objects for a batch /rank call.

    Attributes
    ----------
    scores:      List ordered by final_score descending (rank 1 = best).
    total:       Number of resumes in the batch.
    session_id:  Shared session ID for the batch.
    top_pick:    resume_id of the highest-scoring candidate.
    """

    scores:     list[ResumeScore]
    total:      int = Field(ge=1)
    session_id: str = Field(default="")
    top_pick:   str = Field(default="")

    @model_validator(mode="after")
    def set_derived_fields(self) -> "RankResult":
        """Sort scores, assign rank positions, and set top_pick."""
        self.scores.sort(key=lambda s: s.final_score, reverse=True)
        for i, score in enumerate(self.scores, start=1):
            score.rank = i
        if self.scores:
            self.top_pick = self.scores[0].resume_id
        self.total = len(self.scores)
        return self


# ---------------------------------------------------------------------------
# API request / response models
# ---------------------------------------------------------------------------

class ResumeInput(BaseModel):
    """A single resume submitted for scoring."""
    id:   str = Field(min_length=1, description="Caller-supplied resume identifier")
    text: str = Field(min_length=50,  description="Full resume text (pre-extracted)")


class ScoreRequest(BaseModel):
    """Request body for POST /score — single resume vs single JD."""
    job_description: str        = Field(min_length=50)
    resume:          ResumeInput
    session_id:      str        = Field(default="")


class RankRequest(BaseModel):
    """
    Request body for POST /rank — batch of resumes vs single JD.

    This is the canonical n8n-compatible schema.  Do not change field
    names without updating the n8n HTTP Request node on the Mini PC.
    """
    job_description: str              = Field(min_length=50)
    resumes:         list[ResumeInput] = Field(min_length=1)
    session_id:      str              = Field(default="")

    @field_validator("resumes")
    @classmethod
    def at_least_one_resume(cls, v: list[ResumeInput]) -> list[ResumeInput]:
        """Ensure at least one resume is provided."""
        if not v:
            raise ValueError("resumes list must contain at least one entry.")
        return v


class ExplainRequest(BaseModel):
    """Request body for GET /explain/{id} — multi-turn explanation."""
    session_id: str = Field(min_length=1)
    question:   str = Field(min_length=5)


class HealthResponse(BaseModel):
    """Response body for GET /health."""
    status:         str
    model:          str
    ollama_reachable: bool
    version:        str = "1.0.0"
