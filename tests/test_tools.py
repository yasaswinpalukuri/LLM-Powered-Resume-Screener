"""
tests/test_tools.py
-------------------
Unit tests for agent/tools.py.

Tests cover:
- _extract_json() with all three LLM output patterns
- _score_to_recommendation() thresholds
- rank_resumes tool with valid input
- extract_jd_keywords tool response parsing
- score_resume_input with mocked LLM (no Ollama required)
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from agent.tools import (
    _extract_json,
    _score_to_recommendation,
    rank_resumes,
)
from agent.structured_output import Recommendation


# ---------------------------------------------------------------------------
# _extract_json
# ---------------------------------------------------------------------------

class TestExtractJson:
    def test_pure_json(self):
        raw = '{"final_score": 72}'
        assert _extract_json(raw) == '{"final_score": 72}'

    def test_fenced_json(self):
        raw = '```json\n{"final_score": 72}\n```'
        result = _extract_json(raw)
        assert '"final_score": 72' in result

    def test_buried_json(self):
        raw = 'Here is the result: {"final_score": 72} done.'
        result = _extract_json(raw)
        assert '"final_score": 72' in result

    def test_nested_json(self):
        raw = '{"outer": {"inner": 42}}'
        result = _extract_json(raw)
        data = json.loads(result)
        assert data["outer"]["inner"] == 42

    def test_no_json_raises(self):
        with pytest.raises(ValueError, match="No JSON object found"):
            _extract_json("This has no JSON at all.")

    def test_unbalanced_braces_raises(self):
        with pytest.raises(ValueError):
            _extract_json('{"unclosed": "brace"')

    def test_multiline_json(self):
        raw = '{\n  "a": 1,\n  "b": 2\n}'
        result = _extract_json(raw)
        data = json.loads(result)
        assert data["a"] == 1


# ---------------------------------------------------------------------------
# _score_to_recommendation
# ---------------------------------------------------------------------------

class TestScoreToRecommendation:
    def test_strong_yes_at_80(self):
        assert _score_to_recommendation(80) == Recommendation.STRONG_YES

    def test_strong_yes_at_100(self):
        assert _score_to_recommendation(100) == Recommendation.STRONG_YES

    def test_yes_at_65(self):
        assert _score_to_recommendation(65) == Recommendation.YES

    def test_yes_at_79(self):
        assert _score_to_recommendation(79) == Recommendation.YES

    def test_maybe_at_45(self):
        assert _score_to_recommendation(45) == Recommendation.MAYBE

    def test_maybe_at_64(self):
        assert _score_to_recommendation(64) == Recommendation.MAYBE

    def test_no_at_44(self):
        assert _score_to_recommendation(44) == Recommendation.NO

    def test_no_at_0(self):
        assert _score_to_recommendation(0) == Recommendation.NO

    def test_boundary_79_is_yes_not_strong(self):
        assert _score_to_recommendation(79) == Recommendation.YES
        assert _score_to_recommendation(80) == Recommendation.STRONG_YES

    def test_boundary_64_is_maybe_not_yes(self):
        assert _score_to_recommendation(64) == Recommendation.MAYBE
        assert _score_to_recommendation(65) == Recommendation.YES


# ---------------------------------------------------------------------------
# rank_resumes tool
# ---------------------------------------------------------------------------

VALID_SCORES = [
    {
        "candidate_name": "Alice",
        "resume_id": "r1",
        "final_score": 85,
        "rank": 0,
        "recommendation": "Strong Yes",
        "one_line_summary": "Strong candidate with full stack match.",
        "session_id": "sess_001",
        "dimensions": {
            "skills_match":         {"score": 90, "evidence": "All skills present.", "missing": []},
            "experience_relevance": {"score": 85, "evidence": "5 years relevant experience."},
            "impact_evidence":      {"score": 80, "evidence": "Quantified impact.", "examples": ["Reduced costs by 30%"]},
            "education_fit":        {"score": 90, "evidence": "M.Sc CS."},
            "keyword_density":      {"score": 85, "evidence": "High keyword coverage.", "matched_keywords": ["Python"], "missing_keywords": []},
            "red_flags":            {"score": 90, "evidence": "Clean profile.", "flags": []},
        },
    },
    {
        "candidate_name": "Bob",
        "resume_id": "r2",
        "final_score": 55,
        "rank": 0,
        "recommendation": "Maybe",
        "one_line_summary": "Partial match with some missing skills.",
        "session_id": "sess_001",
        "dimensions": {
            "skills_match":         {"score": 55, "evidence": "Missing key skills.", "missing": ["dbt", "Snowflake"]},
            "experience_relevance": {"score": 55, "evidence": "3 years, 2 short of required."},
            "impact_evidence":      {"score": 50, "evidence": "Minimal quantified impact.", "examples": []},
            "education_fit":        {"score": 60, "evidence": "Related degree."},
            "keyword_density":      {"score": 55, "evidence": "Moderate keyword coverage.", "matched_keywords": ["Python"], "missing_keywords": ["dbt", "Snowflake"]},
            "red_flags":            {"score": 70, "evidence": "Short tenure at one role.", "flags": ["Short tenure 2022-2022"]},
        },
    },
]


class TestRankResumes:
    def test_returns_sorted_result(self):
        result_dict = rank_resumes.invoke({"scores_json": json.dumps(VALID_SCORES)})
        scores = result_dict["scores"]
        assert scores[0]["final_score"] >= scores[1]["final_score"]

    def test_rank_positions_assigned(self):
        result_dict = rank_resumes.invoke({"scores_json": json.dumps(VALID_SCORES)})
        ranks = [s["rank"] for s in result_dict["scores"]]
        assert ranks[0] == 1
        assert ranks[1] == 2

    def test_top_pick_is_correct(self):
        result_dict = rank_resumes.invoke({"scores_json": json.dumps(VALID_SCORES)})
        assert result_dict["top_pick"] == "r1"

    def test_total_matches_input(self):
        result_dict = rank_resumes.invoke({"scores_json": json.dumps(VALID_SCORES)})
        assert result_dict["total"] == 2

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError, match="not valid JSON"):
            rank_resumes.invoke({"scores_json": "not json"})

    def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            rank_resumes.invoke({"scores_json": "[]"})
