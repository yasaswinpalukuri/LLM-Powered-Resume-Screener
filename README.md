# LLM-Powered Resume Screener

> **Project 2 of 3** in a production AI Engineering portfolio.  
> Builds directly on [Project 1 — Multi-Turn Conversational Data Assistant](https://github.com/yasaswinpalukuri/Multi-Turn-Conversational-Data-Assistant).

![CI](https://github.com/YasaswinPalukuri/LLM-Powered-Resume-Screener/actions/workflows/ci.yml/badge.svg)

A production-quality resume screening system that scores, ranks, and explains candidate resumes against job descriptions using a local LLM. Exposes a FastAPI microservice ready to plug into an n8n automation pipeline.

---

## Demo

### Ranked Results
![Ranked Results](docs/screenshot_ranked_results.png)

### Dimension Breakdown — Skills, Experience, Impact, Education, Keywords, Red Flags
![Dimension Breakdown](docs/screenshot_dimension_breakdown.png)

### Multi-Turn Chat — Ask Follow-Up Questions
![Chat](docs/screenshot_chat.png)

### FastAPI — All 4 Endpoints
![API Docs](docs/screenshot_api_docs.png)

---

## What It Does

- Accepts a job description (text or PDF) and a batch of resumes (PDF/TXT)
- Scores every resume 0–100 across 6 weighted dimensions using `qwen2.5:7b` via Ollama
- Ranks all candidates and explains every score with specific evidence from the resume
- Supports multi-turn conversation — *"Why did resume 3 score lower than resume 1?"*
- Stores screening context in ChromaDB — answers follow-up questions without re-processing PDFs
- Exposes a FastAPI REST API compatible with n8n's HTTP Request node for pipeline automation
- Ships a Streamlit UI for interactive demo: upload JD + resumes, see ranked results, chat

---

## Measured Results (Real — Not Estimated)

| Metric | Result |
|--------|--------|
| Unit tests | **63/63 passing** |
| CI pipeline | **GitHub Actions — runs on every push** |
| Scoring accuracy | Strong Yes (90/100) vs No (25/100) correctly ranked |
| Real resume scored | Yasaswin Palukuri Resume.pdf → **80/100 Strong Yes** |
| /score response time (warm) | **~15s per resume** |
| /rank 2-resume batch | **15.04s wall-clock** |
| Avg per resume (parallel) | **7.52s** |
| Throughput | **7.98 resumes/minute** |
| /explain response time | **3.11s** (ChromaDB retrieval — no re-processing) |
| /health response time | **0.35s** |
| Pydantic validation | 100% — every score cross-validated before storage |

---

## Stack

| Layer | Technology |
|-------|-----------|
| LLM inference | Ollama + qwen2.5:7b (local, no API key) |
| Agent framework | LangChain 0.3 |
| Structured output | Pydantic v2 — 6-dimension score schema |
| Vector memory | ChromaDB (reused from Project 1) |
| PDF parsing | PyMuPDF (primary) + pdfplumber (fallback) |
| Batch processing | Python `ThreadPoolExecutor` (3 workers) |
| REST API | FastAPI + uvicorn |
| UI | Streamlit |
| Testing | pytest (63 tests, zero live LLM calls) |
| CI/CD | GitHub Actions |
| Containerisation | Docker |

---

## Project Structure

```
LLM-Powered-Resume-Screener/
├── app.py                        # Streamlit UI
├── api/
│   ├── __init__.py
│   └── main.py                   # FastAPI — /score, /rank, /explain, /health
├── agent/
│   ├── __init__.py
│   ├── screener.py               # Core screening agent
│   ├── tools.py                  # LangChain tools: scorer, ranker, JD extractor
│   ├── memory.py                 # Reused from Project 1 — zero changes
│   ├── prompts.py                # Scoring rubric prompt + few-shot examples
│   └── structured_output.py     # Pydantic models for score schema
├── utils/
│   ├── pdf_parser.py             # PyMuPDF + pdfplumber fallback
│   ├── batch_processor.py        # ThreadPoolExecutor parallel scoring
│   └── metrics.py                # Rolling request stats
├── tests/
│   ├── test_tools.py             # 23 tests
│   ├── test_api.py               # 19 tests
│   ├── test_structured_output.py # 21 tests
│   └── eval_set.json             # 10 JD+resume pairs with expected score ranges
├── docs/
│   ├── screenshot_ranked_results.png
│   ├── screenshot_dimension_breakdown.png
│   ├── screenshot_chat.png
│   └── screenshot_api_docs.png
├── .github/
│   └── workflows/
│       └── ci.yml                # GitHub Actions — runs 63 tests on every push
├── data/
│   └── sample_resumes/
├── requirements.txt
├── .env.example
├── Dockerfile
└── docker-entrypoint.sh
```

---

## Scoring Rubric

Every resume is scored on 6 dimensions — final score is the weighted average:

| Dimension | Weight | What the LLM evaluates |
|-----------|--------|------------------------|
| Skills match | 30% | Exact and adjacent skill overlap with JD |
| Experience relevance | 25% | Role titles, industries, years vs JD |
| Impact evidence | 20% | Quantified achievements (%, $, time saved) |
| Education fit | 10% | Degree level and field vs JD requirements |
| Keyword density | 10% | ATS-relevant terms from JD present in resume |
| Red flags | 5% | Gaps, job-hopping, mismatch signals |

Recommendation thresholds: **80–100** Strong Yes · **65–79** Yes · **45–64** Maybe · **0–44** No

All scores are validated by Pydantic before storage — the weighted average is always recomputed in Python, never trusted from the LLM output.

---

## Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai) running locally with `qwen2.5:7b` pulled
- 8 GB RAM minimum (16 GB recommended for 3 parallel workers)

```bash
ollama pull qwen2.5:7b
```

### Install

```bash
git clone https://github.com/YasaswinPalukuri/llm-resume-screener.git
cd LLM-Powered-Resume-Screener
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Run the Streamlit UI

```bash
streamlit run app.py
```

Open `http://localhost:8501` — upload a JD and resumes, click **Screen Resumes**.

### Run the FastAPI backend

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API docs at `http://localhost:8000/docs`.

### Run tests

```bash
pytest tests/ -v
# 63 passed, 0 failed — no Ollama required
```

---

## API Reference

### POST /score
Score one resume against one JD.

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Senior Data Engineer: Python, dbt, Snowflake required...",
    "resume": {"id": "resume_001", "text": "Jane Smith. 5 years DE..."},
    "session_id": "my_session"
  }'
```

### POST /rank
Score and rank a batch of resumes. **n8n-compatible schema — do not change field names.**

```bash
curl -X POST http://localhost:8000/rank \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Senior Data Engineer: Python, dbt, Snowflake required...",
    "resumes": [
      {"id": "resume_001", "text": "Jane Smith..."},
      {"id": "resume_002", "text": "Bob Jones..."}
    ],
    "session_id": "my_session"
  }'
```

### GET /explain/{session_id}
Ask a follow-up question about a previous screening session.

```bash
curl "http://localhost:8000/explain/my_session?question=Why+did+resume+1+score+higher"
```

### GET /health

```bash
curl http://localhost:8000/health
# {"status": "ok", "model": "qwen2.5:7b", "ollama_reachable": true, ...}
```

---

## Docker

```bash
# Build
docker build -t resume-screener .

# Run (Docker Desktop / WSL — Ollama on host)
docker run -p 8000:8000 -p 8501:8501 \
  -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
  -v $(pwd)/chroma_db:/app/chroma_db \
  resume-screener

# Run on Linux Mini PC (Ollama native on host)
docker run --network=host \
  -v /data/chroma_db:/app/chroma_db \
  resume-screener
```

---

## n8n Integration

The `/rank` endpoint is designed to be called directly from an n8n HTTP Request node in the Career Agent pipeline on the Mini PC. No code changes needed when moving from laptop to Mini PC — only `OLLAMA_BASE_URL` changes.

```json
{
  "job_description": "{{ $json.job_description }}",
  "resumes": [
    { "id": "{{ $json.resume_id }}", "text": "{{ $json.resume_text }}" }
  ],
  "session_id": "{{ $json.session_id }}"
}
```

---

## Resume Bullets (Real Results)

```
• Built LLM-powered resume screening pipeline using qwen2.5:7b achieving correct
  Strong Yes / No ranking on 2-candidate eval with 90 vs 25 score differential

• Engineered 6-dimension Pydantic scoring schema with cross-validated weighted
  average — 63/63 unit tests passing with GitHub Actions CI on every push

• Deployed as FastAPI microservice handling /score, /rank, /explain endpoints
  with 7.52s average latency per resume and 3.11s multi-turn explain responses

• Built parallel batch processor using ThreadPoolExecutor (3 workers) achieving
  7.98 resumes/minute throughput — ready for n8n Career Agent pipeline integration

• Reused ChromaDB memory layer from Project 1 for multi-turn screening context
  retrieval — follow-up questions answered without re-processing PDFs
```

---

## What's Next — Project 3

**Structured Data Extraction from Unstructured Documents**  
Plugs this project's PDF parser and structured output layer into a general-purpose extraction pipeline for invoices, contracts, and job descriptions — feeding the Career Agent's Notion database directly. Project 2's `POST /score` endpoint becomes one tool inside Project 3's broader document intelligence pipeline.

---

## Connection to Project 1

| Capability | Project 1 | Project 2 |
|-----------|-----------|-----------|
| Multi-turn memory | ✅ ChromaDB | ✅ Reused unchanged |
| Structured output | ❌ | ✅ Pydantic 6-dim schema |
| PDF ingestion | ❌ | ✅ PyMuPDF + fallback |
| Batch processing | ❌ | ✅ ThreadPoolExecutor |
| REST API | ❌ | ✅ FastAPI |
| CI/CD | ✅ GitHub Actions | ✅ GitHub Actions |
| Unit tests | 74/74 | 63/63 |
| Response time | 1.95s avg | 7.52s avg (LLM scoring) |
| Memory recall | 0.03s | 3.11s (explain) |
