"""
app.py
------
Streamlit UI for the LLM-Powered Resume Screener.

Tabs
----
1. Screen Resumes  — upload JD + resumes, run batch scoring, see ranked table
2. Chat            — multi-turn conversation about the last screening session
3. API Docs        — link to FastAPI /docs for n8n integration reference

Flow
----
1. User pastes or uploads a Job Description.
2. User uploads 1-10 PDF or TXT resume files.
3. Click "Screen Resumes" → BatchProcessor scores in parallel.
4. Results table shows rank, name, score, recommendation, one-liner.
5. Expandable detail shows all 6 dimension scores + evidence for each resume.
6. Chat tab lets user ask follow-up questions (multi-turn via screener.explain()).

State
-----
All state lives in st.session_state:
  - session_id       : unique per browser session
  - last_rank_result : RankResult from the last batch run
  - screener         : ResumeScreener instance (reused across chat turns)
"""

from __future__ import annotations

import io
import logging
import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from agent.screener import ResumeScreener
from agent.structured_output import ResumeInput, ResumeScore
from utils.batch_processor import run_batch
from utils.pdf_parser import parse_pdf, validate_pdf

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="LLM Resume Screener",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state init
# ---------------------------------------------------------------------------

if "session_id" not in st.session_state:
    st.session_state.session_id = f"session_{uuid.uuid4().hex[:12]}"

if "last_rank_result" not in st.session_state:
    st.session_state.last_rank_result = None

if "screener" not in st.session_state:
    st.session_state.screener = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": str, "content": str}

if "last_metrics" not in st.session_state:
    st.session_state.last_metrics = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_RECOMMENDATION_COLOURS = {
    "Strong Yes": "🟢",
    "Yes":        "🔵",
    "Maybe":      "🟡",
    "No":         "🔴",
}

_MAX_PDF_MB = float(os.getenv("MAX_PDF_SIZE_MB", "5"))
_MAX_WORKERS = int(os.getenv("MAX_WORKERS", "3"))


def _extract_text_from_upload(uploaded_file) -> str | None:
    """
    Extract text from a Streamlit UploadedFile (PDF or TXT).

    Returns the text string or None if extraction fails.
    Displays a Streamlit warning on failure.
    """
    name = uploaded_file.name
    suffix = Path(name).suffix.lower()

    if suffix == ".txt":
        return uploaded_file.read().decode("utf-8", errors="replace")

    if suffix == ".pdf":
        # Write to a temp file so PyMuPDF can open it by path
        tmp_path = Path(f"/tmp/{uuid.uuid4().hex}_{name}")
        try:
            tmp_path.write_bytes(uploaded_file.read())
            validate_pdf(tmp_path, max_mb=_MAX_PDF_MB)
            doc = parse_pdf(tmp_path)
            if doc.warnings:
                for w in doc.warnings:
                    st.warning(f"⚠️ {name}: {w}")
            return doc.text
        except (ValueError, FileNotFoundError) as exc:
            st.error(f"❌ {name}: {exc}")
            return None
        except RuntimeError as exc:
            st.error(f"❌ {name}: Could not parse PDF — {exc}")
            return None
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    st.error(f"❌ {name}: Unsupported file type '{suffix}'. Upload PDF or TXT.")
    return None


def _score_colour(score: int) -> str:
    """Return a colour emoji based on the final score."""
    if score >= 80:
        return "🟢"
    if score >= 65:
        return "🔵"
    if score >= 45:
        return "🟡"
    return "🔴"


def _render_dimension_table(score: ResumeScore) -> None:
    """Render an expandable dimension breakdown for one resume."""
    d = score.dimensions
    rows = [
        ("Skills Match (30%)",         d.skills_match.score,         d.skills_match.evidence),
        ("Experience Relevance (25%)",  d.experience_relevance.score, d.experience_relevance.evidence),
        ("Impact Evidence (20%)",       d.impact_evidence.score,      d.impact_evidence.evidence),
        ("Education Fit (10%)",         d.education_fit.score,        d.education_fit.evidence),
        ("Keyword Density (10%)",       d.keyword_density.score,      d.keyword_density.evidence),
        ("Red Flags (5%)",              d.red_flags.score,            d.red_flags.evidence),
    ]

    col1, col2, col3 = st.columns([3, 1, 5])
    col1.markdown("**Dimension**")
    col2.markdown("**Score**")
    col3.markdown("**Evidence**")
    st.divider()

    for dim_name, dim_score, evidence in rows:
        c1, c2, c3 = st.columns([3, 1, 5])
        c1.write(dim_name)
        c2.write(f"{_score_colour(dim_score)} {dim_score}")
        c3.write(evidence)

    # Missing skills
    missing = d.skills_match.missing
    if missing:
        st.markdown(f"**Missing skills:** `{'`, `'.join(missing)}`")

    # Missing keywords
    missing_kw = d.keyword_density.missing_keywords
    if missing_kw:
        st.markdown(f"**Missing keywords:** `{'`, `'.join(missing_kw[:10])}`")

    # Impact examples
    examples = d.impact_evidence.examples
    if examples:
        st.markdown("**Quantified achievements:**")
        for ex in examples:
            st.markdown(f"- {ex}")

    # Red flags
    flags = d.red_flags.flags
    if flags:
        st.markdown("**⚠️ Red flags:**")
        for f in flags:
            st.markdown(f"- {f}")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📄 Resume Screener")
    st.markdown(f"**Session:** `{st.session_state.session_id[:16]}…`")
    st.markdown("---")
    st.markdown("**Model:** `qwen2.5:7b`")
    st.markdown(f"**Workers:** `{_MAX_WORKERS}`")
    st.markdown("---")

    if st.button("🔄 New Session"):
        st.session_state.session_id      = f"session_{uuid.uuid4().hex[:12]}"
        st.session_state.last_rank_result = None
        st.session_state.screener        = None
        st.session_state.chat_history    = []
        st.session_state.last_metrics    = None
        st.rerun()

    if st.session_state.last_metrics:
        m = st.session_state.last_metrics
        st.markdown("---")
        st.markdown("**Last batch stats**")
        st.metric("Resumes scored", m.get("total", 0))
        st.metric("Succeeded",      m.get("succeeded", 0))
        st.metric("Avg latency",    f"{m.get('avg_per_resume_s', 0):.1f}s")
        st.metric("Throughput",     f"{m.get('throughput_rpm', 0):.1f} rpm")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_screen, tab_chat, tab_api = st.tabs([
    "🔍 Screen Resumes",
    "💬 Chat",
    "🔗 API",
])


# ============================================================
# TAB 1 — Screen Resumes
# ============================================================

with tab_screen:
    st.header("Screen Resumes Against a Job Description")

    # --- Job Description input ---
    st.subheader("1. Job Description")
    jd_input_method = st.radio(
        "Input method",
        ["Paste text", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
    )

    job_description = ""
    if jd_input_method == "Paste text":
        job_description = st.text_area(
            "Paste the job description here",
            height=200,
            placeholder="Senior Data Engineer: Python, dbt, Snowflake, Airflow…",
        )
    else:
        jd_file = st.file_uploader("Upload JD (PDF or TXT)", type=["pdf", "txt"], key="jd_upload")
        if jd_file:
            with st.spinner("Extracting JD text…"):
                extracted = _extract_text_from_upload(jd_file)
                if extracted:
                    job_description = extracted
                    st.success(f"✅ JD loaded — {len(job_description)} chars")
                    with st.expander("Preview JD text"):
                        st.text(job_description[:1000] + ("…" if len(job_description) > 1000 else ""))

    # --- Resume upload ---
    st.subheader("2. Resumes")
    resume_files = st.file_uploader(
        "Upload resumes (PDF or TXT, max 10 files, 5 MB each)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="resume_upload",
    )

    if resume_files:
        st.info(f"📎 {len(resume_files)} file(s) uploaded")

    # --- Run button ---
    st.subheader("3. Run Screening")
    run_col, _ = st.columns([1, 3])
    run_clicked = run_col.button(
        "▶ Screen Resumes",
        type="primary",
        disabled=(not job_description or not resume_files),
    )

    if run_clicked:
        if len(job_description.strip()) < 50:
            st.error("Job description is too short (minimum 50 characters).")
        elif len(resume_files) > 10:
            st.error("Maximum 10 resumes per batch.")
        else:
            # Extract text from all uploads
            resumes: list[ResumeInput] = []
            extraction_errors = 0

            with st.spinner("Parsing uploaded files…"):
                for f in resume_files:
                    text = _extract_text_from_upload(f)
                    if text and len(text.strip()) >= 50:
                        resumes.append(ResumeInput(id=f.name, text=text))
                    else:
                        extraction_errors += 1

            if not resumes:
                st.error("No resumes could be parsed. Check file formats.")
            else:
                if extraction_errors:
                    st.warning(f"⚠️ {extraction_errors} file(s) skipped due to parsing errors.")

                # Progress bar
                progress_bar = st.progress(0, text="Scoring resumes…")
                status_text  = st.empty()

                def update_progress(completed: int, total: int) -> None:
                    pct = completed / total
                    progress_bar.progress(pct, text=f"Scoring… {completed}/{total}")
                    status_text.text(f"Scored {completed} of {total} resumes")

                try:
                    with st.spinner("Running batch screening…"):
                        rank_result, metrics = run_batch(
                            job_description=job_description,
                            resumes=resumes,
                            session_id=st.session_state.session_id,
                            max_workers=_MAX_WORKERS,
                            progress_callback=update_progress,
                        )

                    progress_bar.progress(1.0, text="✅ Screening complete!")
                    status_text.empty()

                    st.session_state.last_rank_result = rank_result
                    st.session_state.last_metrics     = metrics.to_dict()
                    st.session_state.screener = ResumeScreener(
                        session_id=st.session_state.session_id
                    )

                    st.success(
                        f"✅ Screened {metrics.succeeded}/{metrics.total} resumes "
                        f"in {metrics.total_elapsed_s:.1f}s "
                        f"({metrics.throughput_rpm:.1f} rpm)"
                    )

                except Exception as exc:
                    st.error(f"❌ Screening failed: {exc}")
                    logger.error("Batch screening error: %s", exc)

    # --- Results ---
    if st.session_state.last_rank_result:
        result = st.session_state.last_rank_result
        st.markdown("---")
        st.subheader(f"📊 Results — {result.total} Resumes Ranked")
        st.markdown(f"**Top pick:** `{result.top_pick}`")

        for score in result.scores:
            rec_icon = _RECOMMENDATION_COLOURS.get(score.recommendation.value, "⚪")
            score_icon = _score_colour(score.final_score)

            with st.expander(
                f"**Rank {score.rank}** — {score.candidate_name} "
                f"| {score_icon} **{score.final_score}/100** "
                f"| {rec_icon} {score.recommendation.value} "
                f"| `{score.resume_id}`"
            ):
                st.markdown(f"*{score.one_line_summary}*")
                st.markdown("---")
                _render_dimension_table(score)


# ============================================================
# TAB 2 — Chat
# ============================================================

with tab_chat:
    st.header("💬 Ask About Screening Results")

    if not st.session_state.last_rank_result:
        st.info("Run a screening first, then come back here to ask follow-up questions.")
    else:
        result = st.session_state.last_rank_result
        st.markdown(
            f"Asking about session `{st.session_state.session_id[:16]}…` "
            f"— {result.total} resumes screened."
        )

        # Chat history display
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        # Chat input
        if question := st.chat_input("Ask a follow-up question…"):
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    try:
                        if st.session_state.screener is None:
                            st.session_state.screener = ResumeScreener(
                                session_id=st.session_state.session_id
                            )
                        answer = st.session_state.screener.explain(question=question)
                        st.write(answer)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": answer}
                        )
                    except Exception as exc:
                        error_msg = f"Sorry, I couldn't answer that: {exc}"
                        st.error(error_msg)
                        st.session_state.chat_history.append(
                            {"role": "assistant", "content": error_msg}
                        )

        if st.session_state.chat_history:
            if st.button("🗑️ Clear chat history"):
                st.session_state.chat_history = []
                st.rerun()


# ============================================================
# TAB 3 — API
# ============================================================

with tab_api:
    st.header("🔗 API Integration")
    st.markdown("""
    The FastAPI backend runs separately from this UI.
    Start it with:
    ```bash
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
    ```

    Then open **[http://localhost:8000/docs](http://localhost:8000/docs)** for the interactive Swagger UI.
    """)

    st.subheader("n8n Integration — POST /rank")
    st.markdown("Copy this into an n8n HTTP Request node:")
    st.code("""{
  "job_description": "{{ $json.job_description }}",
  "resumes": [
    { "id": "{{ $json.resume_id }}", "text": "{{ $json.resume_text }}" }
  ],
  "session_id": "{{ $json.session_id }}"
}""", language="json")

    st.subheader("curl examples")
    st.code("""# Health check
curl http://localhost:8000/health

# Score one resume
curl -X POST http://localhost:8000/score \\
  -H "Content-Type: application/json" \\
  -d '{
    "job_description": "Senior Data Engineer: Python, dbt, Snowflake required.",
    "resume": {"id": "resume_001", "text": "Jane Smith. 5 years DE. Python dbt Snowflake."},
    "session_id": "my_session"
  }'

# Explain a result
curl "http://localhost:8000/explain/my_session?question=Why+did+resume+1+score+higher"
""", language="bash")

    st.subheader("Current Session")
    st.code(st.session_state.session_id)
    if st.session_state.last_rank_result:
        st.markdown(f"**Top pick:** `{st.session_state.last_rank_result.top_pick}`")
        st.markdown(f"**Resumes scored:** `{st.session_state.last_rank_result.total}`")
