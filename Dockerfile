# LLM-Powered Resume Screener — Dockerfile
#
# Runs both the FastAPI backend (port 8000) and Streamlit UI (port 8501).
# Ollama must run on the HOST machine — the container calls it via
# host.docker.internal (Docker Desktop) or the host IP passed via
# OLLAMA_BASE_URL environment variable.
#
# Build:
#   docker build -t resume-screener .
#
# Run (Docker Desktop / WSL):
#   docker run -p 8000:8000 -p 8501:8501 \
#     -e OLLAMA_BASE_URL=http://host.docker.internal:11434 \
#     -v $(pwd)/chroma_db:/app/chroma_db \
#     resume-screener
#
# Run (Linux — Ollama on host):
#   docker run -p 8000:8000 -p 8501:8501 \
#     -e OLLAMA_BASE_URL=http://172.17.0.1:11434 \
#     -v $(pwd)/chroma_db:/app/chroma_db \
#     resume-screener
#
# Mini PC deployment (no changes to code needed):
#   Same image, same command — OLLAMA_BASE_URL points to localhost
#   since Ollama runs natively on the Mini PC, not in Docker.
#   Use --network=host on Linux for zero-config Ollama access:
#   docker run --network=host \
#     -v /data/chroma_db:/app/chroma_db \
#     resume-screener

FROM python:3.12-slim

# ---------------------------------------------------------------------------
# System dependencies
# ---------------------------------------------------------------------------

RUN apt-get update && apt-get install -y --no-install-recommends \
    # PyMuPDF native deps
    libmupdf-dev \
    # General build tools
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Working directory
# ---------------------------------------------------------------------------

WORKDIR /app

# ---------------------------------------------------------------------------
# Python dependencies — install before copying source so layer is cached
# ---------------------------------------------------------------------------

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Application source
# ---------------------------------------------------------------------------

COPY . .

# Create directories that must exist at runtime
RUN mkdir -p chroma_db data/sample_resumes

# ---------------------------------------------------------------------------
# Environment defaults — override at runtime via -e or .env mount
# ---------------------------------------------------------------------------

ENV OLLAMA_BASE_URL=http://host.docker.internal:11434
ENV OLLAMA_MODEL=qwen2.5:7b
ENV OLLAMA_TEMPERATURE=0.0
ENV OLLAMA_NUM_CTX=8192
ENV CHROMA_PERSIST_DIR=/app/chroma_db
ENV CHROMA_COLLECTION_SCREENER=screening_sessions
ENV API_HOST=0.0.0.0
ENV API_PORT=8000
ENV STREAMLIT_PORT=8501
ENV MAX_WORKERS=3
ENV MAX_PDF_SIZE_MB=5
ENV LOG_LEVEL=INFO

# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------

EXPOSE 8000
EXPOSE 8501

# ---------------------------------------------------------------------------
# Startup script — runs FastAPI + Streamlit concurrently
# ---------------------------------------------------------------------------

COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["/docker-entrypoint.sh"]
