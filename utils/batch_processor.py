"""
utils/batch_processor.py
------------------------
Parallel resume scoring using ThreadPoolExecutor.

Design decisions
----------------
1. max_workers=3 by default — safe for 16GB RAM with one qwen2.5:7b
   instance loaded in Ollama.  Each worker calls the same Ollama HTTP
   endpoint independently; Ollama serialises requests internally so
   there is no GPU contention risk.

2. Each worker creates its OWN ResumeScreener instance with the same
   session_id.  This means each worker gets its own ConversationMemory
   and ChromaDB client — no shared mutable state between threads.
   ChromaDB PersistentClient is thread-safe for concurrent upserts to
   the same collection.

3. Failed resumes produce a zero-score placeholder (via
   ResumeScreener._make_error_score) so the batch always returns N
   results for N inputs — callers never get a shorter list.

4. progress_callback is called from worker threads — if you pass
   st.progress() from Streamlit, wrap it in a thread-safe counter
   (see BatchProcessor.run() which handles this with a Lock).

5. Throughput target: 10 resumes in under 3 minutes on qwen2.5:7b
   locally.  At ~15s per resume with max_workers=3, 10 resumes take
   ~50s in parallel — well within target.

Public API
----------
BatchProcessor          — main class
BatchProcessor.run()    — score N resumes, return RankResult
BatchMetrics            — timing and throughput stats returned alongside results
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from dotenv import load_dotenv

from agent.screener import ResumeScreener
from agent.structured_output import RankResult, ResumeInput, ResumeScore

load_dotenv()
logger = logging.getLogger(__name__)

_DEFAULT_MAX_WORKERS = int(os.getenv("MAX_WORKERS", "3"))


# ---------------------------------------------------------------------------
# Metrics dataclass
# ---------------------------------------------------------------------------

@dataclass
class BatchMetrics:
    """
    Timing and throughput statistics for a batch run.

    Attributes
    ----------
    total:           Number of resumes submitted.
    succeeded:       Number scored without error.
    failed:          Number that produced error placeholders.
    total_elapsed_s: Wall-clock seconds for the entire batch.
    avg_per_resume_s: Average seconds per resume (wall-clock / total).
    throughput_rpm:  Resumes per minute.
    worker_count:    Number of parallel workers used.
    """
    total:            int   = 0
    succeeded:        int   = 0
    failed:           int   = 0
    total_elapsed_s:  float = 0.0
    avg_per_resume_s: float = 0.0
    throughput_rpm:   float = 0.0
    worker_count:     int   = 0
    errors:           list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialise to a plain dict for API responses and logging."""
        return {
            "total":            self.total,
            "succeeded":        self.succeeded,
            "failed":           self.failed,
            "total_elapsed_s":  round(self.total_elapsed_s, 2),
            "avg_per_resume_s": round(self.avg_per_resume_s, 2),
            "throughput_rpm":   round(self.throughput_rpm, 2),
            "worker_count":     self.worker_count,
            "errors":           self.errors,
        }


# ---------------------------------------------------------------------------
# BatchProcessor
# ---------------------------------------------------------------------------

class BatchProcessor:
    """
    Score a list of resumes against a single JD in parallel.

    Parameters
    ----------
    session_id:   Screening session identifier — shared across all workers.
    max_workers:  Thread pool size (default from MAX_WORKERS env var or 3).
    """

    def __init__(
        self,
        session_id: str,
        max_workers: int = _DEFAULT_MAX_WORKERS,
    ) -> None:
        self.session_id  = session_id
        self.max_workers = max_workers
        self._lock       = threading.Lock()
        self._completed  = 0

    def run(
        self,
        job_description: str,
        resumes: list[ResumeInput],
        progress_callback=None,
    ) -> tuple[RankResult, BatchMetrics]:
        """
        Score all resumes in parallel and return a ranked result.

        Parameters
        ----------
        job_description:   Full JD text.
        resumes:           List of ResumeInput objects to score.
        progress_callback: Optional callable(completed: int, total: int).
                           Called in a thread-safe manner after each resume
                           finishes.  Pass st.progress(value) from Streamlit
                           or any other progress handler.

        Returns
        -------
        tuple[RankResult, BatchMetrics]
            RankResult  — all scores ranked by final_score descending.
            BatchMetrics — timing and throughput stats.
        """
        total = len(resumes)
        if total == 0:
            raise ValueError("resumes list must not be empty.")

        self._completed = 0
        scores: list[ResumeScore] = []
        errors: list[str] = []
        t_start = time.perf_counter()

        logger.info(
            "BatchProcessor starting: %d resumes, %d workers, session='%s'",
            total, self.max_workers, self.session_id,
        )

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            # Submit all jobs
            future_to_resume = {
                pool.submit(
                    self._score_one,
                    job_description,
                    resume,
                ): resume
                for resume in resumes
            }

            # Collect results as they complete
            for future in as_completed(future_to_resume):
                resume = future_to_resume[future]
                try:
                    score: ResumeScore = future.result()
                    scores.append(score)
                except Exception as exc:
                    error_msg = (
                        f"resume_id='{resume.id}' failed: {exc}"
                    )
                    logger.error("BatchProcessor: %s", error_msg)
                    errors.append(error_msg)
                    scores.append(
                        ResumeScreener._make_error_score(resume.id, str(exc))
                    )

                # Thread-safe progress update
                with self._lock:
                    self._completed += 1
                    completed_now = self._completed

                if progress_callback:
                    try:
                        progress_callback(completed_now, total)
                    except Exception:
                        pass  # Never let a progress callback crash the batch

        t_elapsed = time.perf_counter() - t_start
        succeeded  = total - len(errors)

        metrics = BatchMetrics(
            total=total,
            succeeded=succeeded,
            failed=len(errors),
            total_elapsed_s=t_elapsed,
            avg_per_resume_s=t_elapsed / total if total else 0.0,
            throughput_rpm=(total / t_elapsed * 60) if t_elapsed > 0 else 0.0,
            worker_count=self.max_workers,
            errors=errors,
        )

        result = RankResult(
            scores=scores,
            total=total,
            session_id=self.session_id,
        )

        logger.info(
            "BatchProcessor done: %d/%d succeeded in %.1fs "
            "(%.1f rpm, top=%s score=%d)",
            succeeded, total, t_elapsed, metrics.throughput_rpm,
            result.top_pick,
            result.scores[0].final_score if result.scores else 0,
        )

        return result, metrics

    def _score_one(
        self,
        job_description: str,
        resume: ResumeInput,
    ) -> ResumeScore:
        """
        Worker function: score a single resume.

        Each call creates a fresh ResumeScreener so there is no shared
        mutable state between threads.  The session_id is shared so all
        results land in the same ChromaDB screening_sessions collection.

        Parameters
        ----------
        job_description: Full JD text.
        resume:          ResumeInput to score.

        Returns
        -------
        ResumeScore — validated Pydantic model.
        """
        screener = ResumeScreener(session_id=self.session_id)
        return screener.screen_one(
            job_description=job_description,
            resume=resume,
            store=True,
        )


# ---------------------------------------------------------------------------
# Convenience function (used by FastAPI endpoint directly)
# ---------------------------------------------------------------------------

def run_batch(
    job_description: str,
    resumes: list[ResumeInput],
    session_id: str,
    max_workers: int = _DEFAULT_MAX_WORKERS,
    progress_callback=None,
) -> tuple[RankResult, BatchMetrics]:
    """
    Module-level convenience wrapper around BatchProcessor.run().

    Parameters
    ----------
    job_description:   Full JD text.
    resumes:           List of ResumeInput objects.
    session_id:        Screening session identifier.
    max_workers:       Thread pool size.
    progress_callback: Optional callable(completed: int, total: int).

    Returns
    -------
    tuple[RankResult, BatchMetrics]
    """
    processor = BatchProcessor(
        session_id=session_id,
        max_workers=max_workers,
    )
    return processor.run(
        job_description=job_description,
        resumes=resumes,
        progress_callback=progress_callback,
    )
