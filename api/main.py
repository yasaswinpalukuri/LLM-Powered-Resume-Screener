"""
api/main.py
-----------
FastAPI application for the LLM-Powered Resume Screener.

Endpoints
---------
POST /score          Score a single resume against a single JD.
POST /rank           Score and rank a batch of resumes against a JD.
                     This is the n8n-compatible endpoint — do not change
                     the request schema without updating the Mini PC workflow.
GET  /explain/{session_id}  Multi-turn explanation of previous screening results.
GET  /health         Returns model status, response time, and version.

Design decisions
----------------
1. All endpoints are stateless from the HTTP perspective — session_id is
   supplied by the caller, not stored server-side in memory.  This means
   any endpoint works identically whether called from Streamlit, n8n, or curl.

2. PDF upload endpoints are intentionally excluded from this file — PDF
   parsing happens in the Streamlit UI (app.py) before text is sent here.
   This keeps the API contract simple: callers always send text, never files.

3. /rank uses run_batch() from batch_processor.py (ThreadPoolExecutor).
   For a single resume use /score — it skips the thread pool overhead.

4. Errors return structured JSON, never raw Python exceptions, so n8n
   can parse failure responses reliably.

5. CORS is enabled for all origins in development.  Tighten in production
   by setting ALLOWED_ORIGINS in .env.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agent.screener import ResumeScreener
from agent.structured_output import (
    ExplainRequest,
    HealthResponse,
    RankRequest,
    ResumeInput,
    ScoreRequest,
)
from utils.batch_processor import run_batch
from utils.metrics import record_request, get_metrics_summary

load_dotenv()
logger = logging.getLogger(__name__)

_VERSION    = "1.0.0"
_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_MODEL      = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")


# ---------------------------------------------------------------------------
# Lifespan — warm up on startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up the Ollama connection on startup."""
    logger.info("Resume Screener API starting — model: %s", _MODEL)
    yield
    logger.info("Resume Screener API shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="LLM-Powered Resume Screener",
    description=(
        "Score and rank resumes against job descriptions using "
        "qwen2.5:7b via Ollama. Multi-turn explanation via ChromaDB memory."
    ),
    version=_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _new_session_id() -> str:
    """Generate a unique session ID if the caller did not supply one."""
    return f"session_{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# POST /score
# ---------------------------------------------------------------------------

@app.post("/score", summary="Score a single resume against a JD")
async def score_endpoint(request: ScoreRequest) -> JSONResponse:
    """
    Score one resume against one job description.

    Returns a fully validated ResumeScore JSON object.
    Use /rank for batch scoring of multiple resumes.

    Request body
    ------------
    job_description: str   Full JD text (min 50 chars)
    resume:          obj   { "id": str, "text": str }
    session_id:      str   Optional — auto-generated if omitted

    Response
    --------
    200  ResumeScore JSON
    422  Validation error (Pydantic)
    500  Scoring failed after 2 attempts
    """
    session_id = request.session_id or _new_session_id()
    t0 = time.perf_counter()

    try:
        screener = ResumeScreener(session_id=session_id)
        result   = screener.screen_one(
            job_description=request.job_description,
            resume=request.resume,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        record_request("score", elapsed, success=True)

        return JSONResponse(
            content={
                "session_id": session_id,
                "elapsed_s":  elapsed,
                "result":     result.model_dump(),
            }
        )

    except RuntimeError as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        record_request("score", elapsed, success=False)
        logger.error("/score failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# POST /rank  — n8n-compatible endpoint
# ---------------------------------------------------------------------------

@app.post("/rank", summary="Score and rank a batch of resumes")
async def rank_endpoint(request: RankRequest) -> JSONResponse:
    """
    Score and rank a batch of resumes against one job description.

    This endpoint is the canonical integration point for the n8n
    Career Agent on the Mini PC.  Do not change the request schema.

    Request body (n8n-compatible)
    -----------------------------
    job_description: str        Full JD text
    resumes:         list       [ { "id": str, "text": str }, ... ]
    session_id:      str        Optional — auto-generated if omitted

    Response
    --------
    200  RankResult JSON  (scores sorted by final_score descending)
    422  Validation error
    500  All resumes failed to score
    """
    session_id = request.session_id or _new_session_id()
    t0 = time.perf_counter()

    try:
        rank_result, metrics = run_batch(
            job_description=request.job_description,
            resumes=request.resumes,
            session_id=session_id,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        record_request("rank", elapsed, success=True)

        return JSONResponse(
            content={
                "session_id": session_id,
                "elapsed_s":  elapsed,
                "metrics":    metrics.to_dict(),
                "result":     rank_result.model_dump(),
            }
        )

    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        record_request("rank", elapsed, success=False)
        logger.error("/rank failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# GET /explain/{session_id}
# ---------------------------------------------------------------------------

@app.get("/explain/{session_id}", summary="Ask a follow-up question about a screening session")
async def explain_endpoint(
    session_id: str,
    question: str = Query(..., min_length=5, description="Follow-up question about the screening results"),
) -> JSONResponse:
    """
    Answer a follow-up question about a previous screening session.

    Retrieves score context from ChromaDB — does NOT re-process PDFs.
    The session must have been created by a prior /score or /rank call.

    Path parameter
    --------------
    session_id: str   The session_id returned by /score or /rank

    Query parameter
    ---------------
    question: str     e.g. "Why did resume 3 score lower than resume 1?"

    Response
    --------
    200  { "session_id": str, "answer": str, "elapsed_s": float }
    400  No question provided
    500  LLM call failed
    """
    t0 = time.perf_counter()

    try:
        screener = ResumeScreener(session_id=session_id)
        answer   = screener.explain(question=question)
        elapsed  = round(time.perf_counter() - t0, 2)
        record_request("explain", elapsed, success=True)

        return JSONResponse(
            content={
                "session_id": session_id,
                "question":   question,
                "answer":     answer,
                "elapsed_s":  elapsed,
            }
        )

    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        record_request("explain", elapsed, success=False)
        logger.error("/explain failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@app.get("/health", summary="Health check — model status and response time")
async def health_endpoint() -> JSONResponse:
    """
    Check API health, Ollama reachability, and model load status.

    Response fields
    ---------------
    status:           "ok" | "degraded"
    model:            Model name from config
    ollama_reachable: bool
    version:          API version string
    metrics:          Rolling request stats
    """
    ollama_ok = False
    t0 = time.perf_counter()

    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{_OLLAMA_URL}/api/tags")
            ollama_ok = resp.status_code == 200
    except Exception:
        ollama_ok = False

    elapsed = round(time.perf_counter() - t0, 3)

    return JSONResponse(
        content={
            "status":           "ok" if ollama_ok else "degraded",
            "model":            _MODEL,
            "ollama_reachable": ollama_ok,
            "ollama_check_s":   elapsed,
            "version":          _VERSION,
            "metrics":          get_metrics_summary(),
        }
    )


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def root():
    return {"message": "LLM-Powered Resume Screener API", "docs": "/docs"}
