FROM python:3.11-slim

WORKDIR /app

# Install system deps for sentence-transformers + chromadb
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first (layer cache)
COPY pyproject.toml poetry.lock* ./

# Install Python deps
RUN pip install poetry && \
    poetry config virtualenvs.create false && \
    poetry install --no-interaction --no-ansi --no-root

# Copy app
COPY backend/ ./backend/
COPY chainlit_app.py ./
COPY .env.example ./

# Create data dir
RUN mkdir -p data

# Expose Chainlit default port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s \
    CMD python -c "import requests; requests.get('http://localhost:8000')" || exit 1

CMD ["chainlit", "run", "chainlit_app.py", "--port", "8000", "--host", "0.0.0.0"]
