"""
tests/test_api.py
-----------------
FastAPI endpoint tests using httpx TestClient.

All LLM calls are mocked — these tests verify API contract, request
validation, response structure, and error handling without requiring
Ollama to be running.
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from agent.structured_output import (
    Dimensions, EducationScore, ExperienceScore,
    ImpactScore, KeywordScore, RankResult,
    Recommendation, RedFlagScore, ResumeScore,
    SkillsMatchScore,
)

client = TestClient(app)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_mock_score(resume_id="r1", score=75) -> ResumeScore:
    """Build a realistic mock ResumeScore for patching screener calls."""
    dims = Dimensions(
        skills_match=SkillsMatchScore(score=score, evidence="Skills match.", missing=[]),
        experience_relevance=ExperienceScore(score=score, evidence="Experience match."),
        impact_evidence=ImpactScore(score=score, evidence="Impact present.", examples=["Saved 20%"]),
        education_fit=EducationScore(score=score, evidence="Degree matches."),
        keyword_density=KeywordScore(score=score, evidence="Keywords present.", matched_keywords=["Python"], missing_keywords=[]),
        red_flags=RedFlagScore(score=score, evidence="No red flags.", flags=[]),
    )
    s = ResumeScore(
        candidate_name="Mock Candidate",
        resume_id=resume_id,
        final_score=score,
        recommendation=Recommendation.YES,
        one_line_summary="Mock candidate with strong technical background.",
        dimensions=dims,
        session_id="mock_session",
    )
    return s


VALID_SCORE_REQUEST = {
    "job_description": "Senior Data Engineer: Python, dbt, Snowflake, Airflow required. 5+ years experience.",
    "resume": {
        "id": "resume_001",
        "text": "Jane Smith. Senior Data Engineer at Stripe for 5 years. Python, dbt, Snowflake, Airflow expert.",
    },
    "session_id": "test_session_001",
}

VALID_RANK_REQUEST = {
    "job_description": "Senior Data Engineer: Python, dbt, Snowflake, Airflow required. 5+ years experience.",
    "resumes": [
        {"id": "r1", "text": "Jane Smith. 5 years data engineering. Python, dbt, Snowflake expert."},
        {"id": "r2", "text": "Bob Jones. 3 years data analyst. SQL, Tableau, some Python experience."},
    ],
    "session_id": "test_session_002",
}


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self):
        with patch("api.main.httpx.AsyncClient") as mock_client:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_client.return_value.__aenter__.return_value.get.return_value = mock_resp
            response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_has_required_fields(self):
        with patch("api.main.httpx.AsyncClient") as mock_client:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_client.return_value.__aenter__.return_value.get.return_value = mock_resp
            response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model" in data
        assert "version" in data
        assert "ollama_reachable" in data

    def test_health_returns_model_name(self):
        with patch("api.main.httpx.AsyncClient") as mock_client:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_client.return_value.__aenter__.return_value.get.return_value = mock_resp
            response = client.get("/health")
        data = response.json()
        assert data["model"] == "qwen2.5:7b"


# ---------------------------------------------------------------------------
# GET /
# ---------------------------------------------------------------------------

class TestRootEndpoint:
    def test_root_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_mentions_screener(self):
        response = client.get("/")
        assert "Resume Screener" in response.json()["message"]


# ---------------------------------------------------------------------------
# POST /score
# ---------------------------------------------------------------------------

class TestScoreEndpoint:
    def test_score_returns_200_with_mock(self):
        mock_score = _make_mock_score("resume_001", 75)
        with patch("api.main.ResumeScreener") as MockScreener:
            MockScreener.return_value.screen_one.return_value = mock_score
            response = client.post("/score", json=VALID_SCORE_REQUEST)
        assert response.status_code == 200

    def test_score_response_has_result_key(self):
        mock_score = _make_mock_score("resume_001", 75)
        with patch("api.main.ResumeScreener") as MockScreener:
            MockScreener.return_value.screen_one.return_value = mock_score
            response = client.post("/score", json=VALID_SCORE_REQUEST)
        data = response.json()
        assert "result" in data
        assert "session_id" in data
        assert "elapsed_s" in data

    def test_score_result_has_final_score(self):
        mock_score = _make_mock_score("resume_001", 75)
        with patch("api.main.ResumeScreener") as MockScreener:
            MockScreener.return_value.screen_one.return_value = mock_score
            response = client.post("/score", json=VALID_SCORE_REQUEST)
        data = response.json()
        assert data["result"]["final_score"] == 75

    def test_score_missing_jd_returns_422(self):
        bad_request = {
            "resume": {"id": "r1", "text": "Jane Smith engineer with Python skills."},
        }
        response = client.post("/score", json=bad_request)
        assert response.status_code == 422

    def test_score_short_jd_returns_422(self):
        bad_request = {
            "job_description": "Too short",
            "resume": {"id": "r1", "text": "Jane Smith engineer with Python skills."},
        }
        response = client.post("/score", json=bad_request)
        assert response.status_code == 422

    def test_score_runtime_error_returns_500(self):
        with patch("api.main.ResumeScreener") as MockScreener:
            MockScreener.return_value.screen_one.side_effect = RuntimeError("LLM failed")
            response = client.post("/score", json=VALID_SCORE_REQUEST)
        assert response.status_code == 500


# ---------------------------------------------------------------------------
# POST /rank
# ---------------------------------------------------------------------------

class TestRankEndpoint:
    def _make_mock_rank_result(self) -> RankResult:
        s1 = _make_mock_score("r1", 75)
        s2 = _make_mock_score("r2", 55)
        return RankResult(scores=[s1, s2], total=2, session_id="mock_session")

    def test_rank_returns_200_with_mock(self):
        mock_result = self._make_mock_rank_result()
        mock_metrics = MagicMock()
        mock_metrics.to_dict.return_value = {"total": 2, "succeeded": 2}
        with patch("api.main.run_batch", return_value=(mock_result, mock_metrics)):
            response = client.post("/rank", json=VALID_RANK_REQUEST)
        assert response.status_code == 200

    def test_rank_response_structure(self):
        mock_result = self._make_mock_rank_result()
        mock_metrics = MagicMock()
        mock_metrics.to_dict.return_value = {"total": 2, "succeeded": 2}
        with patch("api.main.run_batch", return_value=(mock_result, mock_metrics)):
            response = client.post("/rank", json=VALID_RANK_REQUEST)
        data = response.json()
        assert "result" in data
        assert "metrics" in data
        assert "session_id" in data
        assert "elapsed_s" in data

    def test_rank_result_is_sorted(self):
        mock_result = self._make_mock_rank_result()
        mock_metrics = MagicMock()
        mock_metrics.to_dict.return_value = {}
        with patch("api.main.run_batch", return_value=(mock_result, mock_metrics)):
            response = client.post("/rank", json=VALID_RANK_REQUEST)
        scores = response.json()["result"]["scores"]
        assert scores[0]["final_score"] >= scores[1]["final_score"]

    def test_rank_empty_resumes_returns_422(self):
        bad_request = {
            "job_description": "Senior Data Engineer: Python, dbt, Snowflake required for this role.",
            "resumes": [],
        }
        response = client.post("/rank", json=bad_request)
        assert response.status_code == 422

    def test_rank_n8n_compatible_fields(self):
        """Verify n8n request schema is accepted."""
        mock_result = self._make_mock_rank_result()
        mock_metrics = MagicMock()
        mock_metrics.to_dict.return_value = {}
        n8n_request = {
            "job_description": "Senior Data Engineer: Python, dbt, Snowflake, Airflow required.",
            "resumes": [{"id": "resume_abc", "text": "Jane Smith. Python, dbt, Snowflake expert with 5 years experience."}],
            "session_id": "n8n_session_xyz",
        }
        with patch("api.main.run_batch", return_value=(mock_result, mock_metrics)):
            response = client.post("/rank", json=n8n_request)
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# GET /explain/{session_id}
# ---------------------------------------------------------------------------

class TestExplainEndpoint:
    def test_explain_returns_200_with_mock(self):
        with patch("api.main.ResumeScreener") as MockScreener:
            MockScreener.return_value.explain.return_value = (
                "Resume 1 scored higher because it had exact skill matches "
                "for Python, dbt, and Snowflake."
            )
            response = client.get(
                "/explain/test_session_001",
                params={"question": "Why did resume 1 score higher than resume 2?"},
            )
        assert response.status_code == 200

    def test_explain_response_has_answer(self):
        with patch("api.main.ResumeScreener") as MockScreener:
            MockScreener.return_value.explain.return_value = "Resume 1 scored higher."
            response = client.get(
                "/explain/test_session_001",
                params={"question": "Why did resume 1 score higher than resume 2?"},
            )
        data = response.json()
        assert "answer" in data
        assert "question" in data
        assert "session_id" in data

    def test_explain_missing_question_returns_422(self):
        response = client.get("/explain/test_session_001")
        assert response.status_code == 422
