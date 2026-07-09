"""
tests/test_structured_output.py
--------------------------------
Unit tests for agent/structured_output.py.

Tests cover:
- Valid ResumeScore construction and weighted score validation
- Recommendation thresholds
- RankResult sorting and rank assignment
- Field validation (score bounds, min lengths)
- compute_final_score() arithmetic
- RankRequest n8n-compatible schema
"""

import pytest
from pydantic import ValidationError

from agent.structured_output import (
    DIMENSION_WEIGHTS,
    Dimensions,
    EducationScore,
    ExperienceScore,
    HealthResponse,
    ImpactScore,
    KeywordScore,
    RankRequest,
    RankResult,
    Recommendation,
    RedFlagScore,
    ResumeInput,
    ResumeScore,
    ScoreRequest,
    SkillsMatchScore,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_dimensions(
    skills=75, exp=70, impact=65, edu=80, kw=70, flags=90
) -> Dimensions:
    """Build a Dimensions object with configurable scores."""
    return Dimensions(
        skills_match=SkillsMatchScore(
            score=skills,
            evidence="Python, SQL present.",
            missing=["Snowflake"],
        ),
        experience_relevance=ExperienceScore(
            score=exp,
            evidence="2 years data engineering.",
        ),
        impact_evidence=ImpactScore(
            score=impact,
            evidence="Reduced latency by 40%.",
            examples=["Reduced latency by 40%"],
        ),
        education_fit=EducationScore(
            score=edu,
            evidence="B.Tech CS matches requirement.",
        ),
        keyword_density=KeywordScore(
            score=kw,
            evidence="Good ATS coverage.",
            matched_keywords=["Python", "SQL"],
            missing_keywords=["dbt"],
        ),
        red_flags=RedFlagScore(
            score=flags,
            evidence="No gaps detected.",
            flags=[],
        ),
    )


def make_resume_score(
    resume_id="resume_001",
    final_score=72,
    recommendation=Recommendation.YES,
    **dim_kwargs,
) -> ResumeScore:
    """Build a valid ResumeScore with computed final_score."""
    dims = make_dimensions(**dim_kwargs)
    # Compute correct final score to avoid validation error
    computed = round(
        dims.skills_match.score         * DIMENSION_WEIGHTS["skills_match"]
        + dims.experience_relevance.score * DIMENSION_WEIGHTS["experience_relevance"]
        + dims.impact_evidence.score      * DIMENSION_WEIGHTS["impact_evidence"]
        + dims.education_fit.score        * DIMENSION_WEIGHTS["education_fit"]
        + dims.keyword_density.score      * DIMENSION_WEIGHTS["keyword_density"]
        + dims.red_flags.score            * DIMENSION_WEIGHTS["red_flags"]
    )
    return ResumeScore(
        candidate_name="John Doe",
        resume_id=resume_id,
        final_score=computed,
        recommendation=recommendation,
        one_line_summary="Strong Python/SQL background, lacks Snowflake.",
        dimensions=dims,
    )


# ---------------------------------------------------------------------------
# DIMENSION_WEIGHTS
# ---------------------------------------------------------------------------

class TestDimensionWeights:
    def test_weights_sum_to_one(self):
        assert abs(sum(DIMENSION_WEIGHTS.values()) - 1.0) < 1e-9

    def test_all_six_dimensions_present(self):
        expected = {
            "skills_match", "experience_relevance", "impact_evidence",
            "education_fit", "keyword_density", "red_flags",
        }
        assert set(DIMENSION_WEIGHTS.keys()) == expected


# ---------------------------------------------------------------------------
# ResumeScore construction
# ---------------------------------------------------------------------------

class TestResumeScore:
    def test_valid_score_constructs(self):
        score = make_resume_score()
        assert score.candidate_name == "John Doe"
        assert 0 <= score.final_score <= 100

    def test_compute_final_score_matches(self):
        score = make_resume_score()
        assert score.final_score == score.compute_final_score()

    def test_final_score_within_tolerance(self):
        """final_score within ±2 of weighted average is accepted."""
        dims = make_dimensions(skills=80, exp=80, impact=80, edu=80, kw=80, flags=80)
        computed = 80  # all equal weights → 80
        # ±1 should be fine
        score = ResumeScore(
            candidate_name="Test",
            resume_id="r1",
            final_score=81,
            recommendation=Recommendation.STRONG_YES,
            one_line_summary="Strong candidate across all dimensions.",
            dimensions=dims,
        )
        assert score.final_score == 81

    def test_final_score_exceeds_tolerance_raises(self):
        """final_score >2 away from weighted average raises ValidationError."""
        dims = make_dimensions(skills=80, exp=80, impact=80, edu=80, kw=80, flags=80)
        with pytest.raises(ValidationError):
            ResumeScore(
                candidate_name="Test",
                resume_id="r1",
                final_score=90,  # 10 points off
                recommendation=Recommendation.STRONG_YES,
                one_line_summary="Strong candidate.",
                dimensions=dims,
            )

    def test_score_out_of_range_raises(self):
        dims = make_dimensions()
        with pytest.raises(ValidationError):
            ResumeScore(
                candidate_name="Test",
                resume_id="r1",
                final_score=101,  # > 100
                recommendation=Recommendation.YES,
                one_line_summary="Test summary for invalid score.",
                dimensions=dims,
            )

    def test_empty_candidate_name_raises(self):
        dims = make_dimensions()
        with pytest.raises(ValidationError):
            ResumeScore(
                candidate_name="",
                resume_id="r1",
                final_score=72,
                recommendation=Recommendation.YES,
                one_line_summary="Test summary here.",
                dimensions=dims,
            )

    def test_short_summary_raises(self):
        dims = make_dimensions()
        with pytest.raises(ValidationError):
            ResumeScore(
                candidate_name="Test",
                resume_id="r1",
                final_score=72,
                recommendation=Recommendation.YES,
                one_line_summary="Too short",  # < 10 chars
                dimensions=dims,
            )

    def test_model_dump_serialisable(self):
        score = make_resume_score()
        data = score.model_dump()
        assert isinstance(data, dict)
        assert "dimensions" in data
        assert "final_score" in data


# ---------------------------------------------------------------------------
# Recommendation enum
# ---------------------------------------------------------------------------

class TestRecommendation:
    def test_all_four_values_exist(self):
        assert Recommendation.STRONG_YES.value == "Strong Yes"
        assert Recommendation.YES.value        == "Yes"
        assert Recommendation.MAYBE.value      == "Maybe"
        assert Recommendation.NO.value         == "No"


# ---------------------------------------------------------------------------
# RankResult
# ---------------------------------------------------------------------------

class TestRankResult:
    def test_scores_sorted_descending(self):
        s1 = make_resume_score("r1", skills=60, exp=60, impact=60, edu=60, kw=60, flags=60)
        s2 = make_resume_score("r2", skills=90, exp=90, impact=90, edu=90, kw=90, flags=90)
        s3 = make_resume_score("r3", skills=75, exp=75, impact=75, edu=75, kw=75, flags=75)
        result = RankResult(scores=[s1, s2, s3], total=3, session_id="sess")
        assert result.scores[0].final_score >= result.scores[1].final_score
        assert result.scores[1].final_score >= result.scores[2].final_score

    def test_rank_positions_assigned(self):
        s1 = make_resume_score("r1", skills=60, exp=60, impact=60, edu=60, kw=60, flags=60)
        s2 = make_resume_score("r2", skills=90, exp=90, impact=90, edu=90, kw=90, flags=90)
        result = RankResult(scores=[s1, s2], total=2, session_id="sess")
        assert result.scores[0].rank == 1
        assert result.scores[1].rank == 2

    def test_top_pick_is_highest_scorer(self):
        s1 = make_resume_score("r1", skills=60, exp=60, impact=60, edu=60, kw=60, flags=60)
        s2 = make_resume_score("r2", skills=90, exp=90, impact=90, edu=90, kw=90, flags=90)
        result = RankResult(scores=[s1, s2], total=2, session_id="sess")
        assert result.top_pick == "r2"

    def test_total_updated_to_actual_count(self):
        s1 = make_resume_score("r1")
        result = RankResult(scores=[s1], total=99, session_id="sess")
        assert result.total == 1  # overridden by model_validator


# ---------------------------------------------------------------------------
# API request models
# ---------------------------------------------------------------------------

class TestRankRequest:
    def test_valid_rank_request(self):
        req = RankRequest(
            job_description="Senior Data Engineer: Python, dbt, Snowflake, 5+ years experience required.",
            resumes=[ResumeInput(id="r1", text="Jane Smith. 5 years data engineering. Python, dbt, Snowflake expert.")],
            session_id="sess_001",
        )
        assert req.session_id == "sess_001"
        assert len(req.resumes) == 1

    def test_empty_resumes_raises(self):
        with pytest.raises(ValidationError):
            RankRequest(
                job_description="Senior Data Engineer: Python, dbt, Snowflake, 5+ years experience required.",
                resumes=[],
            )

    def test_short_jd_raises(self):
        with pytest.raises(ValidationError):
            RankRequest(
                job_description="Too short",
                resumes=[ResumeInput(id="r1", text="Jane Smith. 5 years data engineering. Python, dbt, Snowflake expert.")],
            )

    def test_short_resume_text_raises(self):
        with pytest.raises(ValidationError):
            RankRequest(
                job_description="Senior Data Engineer: Python, dbt, Snowflake, 5+ years experience required.",
                resumes=[ResumeInput(id="r1", text="Too short")],
            )

    def test_n8n_compatible_schema_fields(self):
        """Verify the exact field names the n8n HTTP Request node expects."""
        req = RankRequest(
            job_description="Senior Data Engineer: Python, dbt, Snowflake, Airflow required for this role.",
            resumes=[ResumeInput(id="resume_1", text="Jane Smith. Python, dbt, Snowflake, Airflow. 5 years experience.")],
            session_id="n8n_session_001",
        )
        data = req.model_dump()
        assert "job_description" in data
        assert "resumes" in data
        assert "session_id" in data
        assert data["resumes"][0]["id"] == "resume_1"


# ---------------------------------------------------------------------------
# HealthResponse
# ---------------------------------------------------------------------------

class TestHealthResponse:
    def test_health_response_constructs(self):
        h = HealthResponse(
            status="ok",
            model="qwen2.5:7b",
            ollama_reachable=True,
        )
        assert h.version == "1.0.0"
        assert h.ollama_reachable is True
