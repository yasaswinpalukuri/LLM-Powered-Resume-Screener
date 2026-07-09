"""
agent/screener.py
-----------------
Core screening agent for the LLM-Powered Resume Screener.

This module wires together:
  - tools.py        (score_resume_input, extract_jd_keywords, rank_resumes tool)
  - memory.py       (ConversationMemory from Project 1, reused unchanged)
  - structured_output.py (ResumeScore, RankResult)
  - prompts.py      (build_explain_prompt)

It exposes two primary methods:

  screen_one(jd, resume, session_id)  → ResumeScore
  screen_batch(jd, resumes, session_id) → RankResult

And one multi-turn method:

  explain(question, session_id)       → str

ChromaDB collections
--------------------
Project 1 memory.py uses collection "conversation_history".
This agent uses a SEPARATE collection "screening_sessions" so the two
projects never collide in the same chroma_db directory.
The screening collection stores: JD text, resume text, score JSON,
timestamp, session_id — everything needed to answer follow-up questions
without re-processing PDFs.

Memory flow for explain()
-------------------------
1. User asks "why did resume 3 score lower than resume 1?"
2. explain() calls search_history() on the screening collection
   to retrieve the relevant ResumeScore JSON blobs.
3. Those blobs are passed to build_explain_prompt() as context.
4. The LLM answers in plain English using only the stored evidence.
5. The Q&A is stored back via add_turn() so the session is auditable.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone

import chromadb
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from agent.memory import ConversationMemory
from agent.prompts import build_explain_prompt
from agent.structured_output import RankResult, ResumeInput, ResumeScore
from agent.tools import get_llm, score_resume_input

load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Screening ChromaDB collection — separate from Project 1
# ---------------------------------------------------------------------------

_SCREENING_COLLECTION = os.getenv(
    "CHROMA_COLLECTION_SCREENER", "screening_sessions"
)
_CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")


def _get_screening_collection() -> chromadb.Collection:
    """
    Return (or create) the ChromaDB collection for screening results.

    Uses the same persist directory as Project 1 but a different
    collection name so the two never interfere.
    """
    client = chromadb.PersistentClient(path=_CHROMA_PERSIST_DIR)
    return client.get_or_create_collection(
        name=_SCREENING_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# Screener
# ---------------------------------------------------------------------------

class ResumeScreener:
    """
    Orchestrates resume scoring, ranking, memory, and multi-turn explanation.

    Parameters
    ----------
    session_id:  Unique identifier for this screening session.
                 All scores and turns are tagged with this ID.
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self._memory = ConversationMemory(session_id=session_id)
        self._screening_col = _get_screening_collection()
        self._llm = get_llm()
        logger.info(
            "ResumeScreener initialised — session_id='%s', "
            "screening collection='%s'",
            session_id, _SCREENING_COLLECTION,
        )

    # ------------------------------------------------------------------
    # Public: score one resume
    # ------------------------------------------------------------------

    def screen_one(
        self,
        job_description: str,
        resume: ResumeInput,
        store: bool = True,
    ) -> ResumeScore:
        """
        Score a single resume against a job description.

        Parameters
        ----------
        job_description: Full JD text.
        resume:          ResumeInput with id and text.
        store:           If True, persist the result to ChromaDB and
                         ConversationMemory (default True).

        Returns
        -------
        ResumeScore — validated Pydantic model.
        """
        t0 = time.perf_counter()
        result = score_resume_input(
            resume_input=resume,
            job_description=job_description,
            session_id=self.session_id,
        )
        elapsed = round(time.perf_counter() - t0, 2)

        if store:
            self._store_score(
                resume_id=resume.id,
                resume_text=resume.text,
                job_description=job_description,
                score=result,
                elapsed=elapsed,
            )

        logger.info(
            "screen_one: resume_id='%s' → score=%d (%s) in %.2fs",
            resume.id, result.final_score, result.recommendation.value, elapsed,
        )
        return result

    # ------------------------------------------------------------------
    # Public: score a batch
    # ------------------------------------------------------------------

    def screen_batch(
        self,
        job_description: str,
        resumes: list[ResumeInput],
        progress_callback=None,
    ) -> RankResult:
        """
        Score a batch of resumes and return a ranked result.

        Scoring is done sequentially here; batch_processor.py wraps
        this with ThreadPoolExecutor for parallel calls.

        Parameters
        ----------
        job_description:   Full JD text.
        resumes:           List of ResumeInput objects.
        progress_callback: Optional callable(completed: int, total: int)
                           called after each resume is scored — used by
                           Streamlit's st.progress() integration.

        Returns
        -------
        RankResult — sorted by final_score descending, ranks assigned.
        """
        scores: list[ResumeScore] = []
        total = len(resumes)

        for i, resume in enumerate(resumes, start=1):
            try:
                score = self.screen_one(
                    job_description=job_description,
                    resume=resume,
                    store=True,
                )
                scores.append(score)
            except RuntimeError as exc:
                # One failed resume should not abort the whole batch.
                logger.error(
                    "screen_batch: failed to score resume_id='%s': %s",
                    resume.id, exc,
                )
                # Insert a zero-score placeholder so ranking is complete.
                scores.append(
                    self._make_error_score(resume.id, str(exc))
                )

            if progress_callback:
                progress_callback(i, total)

        result = RankResult(
            scores=scores,
            total=total,
            session_id=self.session_id,
        )

        # Store the final ranking summary in memory for explain() calls
        self._memory.add_turn(
            user_question=f"Batch screening of {total} resumes",
            assistant_answer=self._rank_summary(result),
            code_used="screen_batch()",
            response_time_s=0.0,
        )

        logger.info(
            "screen_batch: %d/%d scored — top pick: '%s' (%d)",
            len([s for s in scores if s.final_score > 0]),
            total,
            result.top_pick,
            result.scores[0].final_score if result.scores else 0,
        )
        return result

    # ------------------------------------------------------------------
    # Public: multi-turn explanation
    # ------------------------------------------------------------------

    def explain(self, question: str) -> str:
        """
        Answer a follow-up question about this screening session.

        Retrieves relevant score context from ChromaDB, passes it to
        the LLM, and stores the Q&A in ConversationMemory.

        Parameters
        ----------
        question: The recruiter's natural-language question.
                  e.g. "Why did resume 3 score lower than resume 1?"

        Returns
        -------
        str — plain-English answer from the LLM.
        """
        t0 = time.perf_counter()

        # Retrieve relevant scoring context from the screening collection
        context = self._retrieve_context(question)

        if not context:
            # Fall back to recent conversation turns
            context = self._memory.get_chat_history_str()

        if not context:
            return (
                "I don't have any screening results stored for this session yet. "
                "Please run a screening first, then ask follow-up questions."
            )

        prompt = build_explain_prompt(
            question=question,
            screening_context=context,
            session_id=self.session_id,
        )

        response = self._llm.invoke([
            SystemMessage(content=(
                "You are a helpful recruiter assistant explaining resume "
                "screening results. Be specific, cite scores and evidence. "
                "Answer in plain English — no JSON."
            )),
            HumanMessage(content=prompt),
        ])

        answer = response.content if hasattr(response, "content") else str(response)
        elapsed = round(time.perf_counter() - t0, 2)

        # Store the Q&A in Project 1 memory layer for audit trail
        self._memory.add_turn(
            user_question=question,
            assistant_answer=answer,
            code_used="explain()",
            response_time_s=elapsed,
        )

        logger.info(
            "explain: answered in %.2fs for session_id='%s'",
            elapsed, self.session_id,
        )
        return answer

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _store_score(
        self,
        resume_id: str,
        resume_text: str,
        job_description: str,
        score: ResumeScore,
        elapsed: float,
    ) -> None:
        """Persist a ResumeScore to the screening ChromaDB collection."""
        doc_id = f"{self.session_id}::{resume_id}"
        document = json.dumps(score.model_dump(), default=str)
        metadata = {
            "session_id":    self.session_id,
            "resume_id":     resume_id,
            "final_score":   score.final_score,
            "recommendation": score.recommendation.value,
            "candidate_name": score.candidate_name,
            "timestamp":     datetime.now(timezone.utc).isoformat(),
            "elapsed_s":     elapsed,
        }

        try:
            self._screening_col.upsert(
                ids=[doc_id],
                documents=[document],
                metadatas=[metadata],
            )
            logger.debug("Stored score for resume_id='%s'", resume_id)
        except Exception as exc:
            logger.error("Failed to store score for resume_id='%s': %s", resume_id, exc)

    def _retrieve_context(self, query: str, n_results: int = 5) -> str:
        """
        Retrieve the most relevant scoring documents for *query*.

        Returns a formatted string ready to embed in build_explain_prompt().
        Returns empty string if nothing is found or collection is empty.
        """
        try:
            count = self._screening_col.count()
            if count == 0:
                return ""
            results = self._screening_col.query(
                query_texts=[query],
                n_results=min(n_results, count),
                where={"session_id": self.session_id},
            )
            docs = results.get("documents", [[]])[0]
            if not docs:
                return ""
            return "\n\n---\n\n".join(docs)
        except Exception as exc:
            logger.warning("Context retrieval failed: %s", exc)
            return ""

    def _rank_summary(self, result: RankResult) -> str:
        """Format a short ranking summary for ConversationMemory storage."""
        lines = [f"Batch screening complete — {result.total} resumes ranked:"]
        for s in result.scores:
            lines.append(
                f"  Rank {s.rank}: {s.candidate_name} "
                f"(id={s.resume_id}, score={s.final_score}, "
                f"{s.recommendation.value})"
            )
        return "\n".join(lines)

    @staticmethod
    def _make_error_score(resume_id: str, error_msg: str) -> ResumeScore:
        """
        Return a zero-score placeholder for a resume that failed to score.

        Ensures batch results are always complete even if one resume errors.
        """
        from agent.structured_output import (
            Dimensions, SkillsMatchScore, ExperienceScore,
            ImpactScore, EducationScore, KeywordScore, RedFlagScore,
            Recommendation,
        )
        zero_dim = {"score": 0, "evidence": f"Scoring failed: {error_msg[:100]}"}
        return ResumeScore(
            candidate_name="[Scoring Error]",
            resume_id=resume_id,
            final_score=0,
            recommendation=Recommendation.NO,
            one_line_summary=f"Could not score this resume: {error_msg[:80]}",
            dimensions=Dimensions(
                skills_match=SkillsMatchScore(**zero_dim, missing=[]),
                experience_relevance=ExperienceScore(**zero_dim),
                impact_evidence=ImpactScore(**zero_dim, examples=[]),
                education_fit=EducationScore(**zero_dim),
                keyword_density=KeywordScore(**zero_dim, matched_keywords=[], missing_keywords=[]),
                red_flags=RedFlagScore(**zero_dim, flags=["Scoring error"]),
            ),
        )
