#!/bin/bash
# docker-entrypoint.sh
# Starts FastAPI and Streamlit concurrently.
# FastAPI is the primary process — if it dies, the container exits.

set -e

echo "============================================"
echo "  LLM-Powered Resume Screener"
echo "  FastAPI  → http://0.0.0.0:${API_PORT:-8000}"
echo "  Streamlit → http://0.0.0.0:${STREAMLIT_PORT:-8501}"
echo "  Ollama   → ${OLLAMA_BASE_URL}"
echo "  Model    → ${OLLAMA_MODEL}"
echo "============================================"

# Start Streamlit in the background
streamlit run app.py \
    --server.port "${STREAMLIT_PORT:-8501}" \
    --server.address "0.0.0.0" \
    --server.headless true \
    --browser.gatherUsageStats false \
    &

STREAMLIT_PID=$!
echo "Streamlit started (PID $STREAMLIT_PID)"

# Start FastAPI in the foreground (primary process)
exec uvicorn api.main:app \
    --host "${API_HOST:-0.0.0.0}" \
    --port "${API_PORT:-8000}" \
    --log-level "${LOG_LEVEL:-info}"
