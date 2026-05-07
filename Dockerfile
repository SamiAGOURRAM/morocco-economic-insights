FROM python:3.11-slim

WORKDIR /app

# System deps for sentence-transformers, chromadb, statsmodels, plotly.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as a non-root `user` with UID 1000.
# Cache dirs need to be writable by that user — set HOME accordingly.
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    TRANSFORMERS_CACHE=/home/user/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/home/user/.cache/sentence-transformers \
    PYTHONUNBUFFERED=1

# Copy dependency manifests first for layer caching
COPY pyproject.toml poetry.lock* ./

RUN pip install --no-cache-dir poetry==1.8.3 \
 && poetry config virtualenvs.create false \
 && poetry install --no-interaction --no-ansi --no-root --without dev

# Copy app code (the indicator DB is fetched from GitHub on first boot —
# HF Spaces' git refuses raw binaries without LFS/Xet, so we keep it out of
# the repo and let `_ensure_db_present()` in server.py download it).
COPY backend/ ./backend/

# Create writable dirs that the agent will populate at runtime
RUN mkdir -p data/chroma_db /home/user/.cache \
 && useradd -m -u 1000 user || true \
 && chown -R 1000:1000 /app /home/user

USER 1000

# HF Spaces convention: container must listen on 7860
ENV PORT=7860 \
    LLM_PROVIDER=opencode_zen \
    SQL_MODEL=minimax-m2.5-free \
    SQLITE_PATH=data/morocco.db \
    CHROMA_PATH=data/chroma_db \
    LOG_LEVEL=WARNING

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s \
    CMD curl -fsS http://localhost:7860/api/health || exit 1

CMD ["uvicorn", "backend.app.api.server:app", "--host", "0.0.0.0", "--port", "7860"]
