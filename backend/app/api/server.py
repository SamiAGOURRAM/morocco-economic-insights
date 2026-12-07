"""
FastAPI server exposing the Vanna 2.0 agent as a REST API for the prompt-kit frontend.

Run:  .venv\Scripts\python.exe -m uvicorn backend.app.api.server:app --port 8080 --reload

Endpoints:
  POST /api/chat      — ask a question, get answer + chart + data
  GET  /api/cache     — cache stats
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

# Load env before importing anything that reads env vars
from dotenv import load_dotenv

_env = Path(__file__).resolve().parent.parent.parent.parent / ".env.local"
if _env.exists():
    load_dotenv(_env)

os.environ.setdefault("LLM_PROVIDER", "opencode_zen")
os.environ.setdefault("SQL_MODEL", "minimax-m2.5-free")
os.environ.setdefault("SQLITE_PATH", "data/morocco.db")
os.environ.setdefault("LOG_LEVEL", "WARNING")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.app.rag.vanna_client import chat, _send_message_async
from backend.app.rag.cache import get_cache

logger = logging.getLogger("api.server")

app = FastAPI(title="Morocco Economic Insights API", version="0.2.0")

# CORS — wide open for now. Tighten to the deployed Vercel domain once known.
_cors_origins = os.environ.get("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _cors_origins if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


DB_DOWNLOAD_URL = os.environ.get(
    "MOROCCO_DB_URL",
    # Pinned to a commit SHA that still contains the DB. We later remove the
    # binary from the working tree to satisfy HF Spaces' git, but a raw URL to
    # a specific SHA stays valid forever.
    "https://raw.githubusercontent.com/SamiAGOURRAM/morocco-economic-insights/"
    "06bee5cc072f2c46ab7da2042b4cf397f4b847e4/data/morocco.db",
)


def _ensure_db_present() -> None:
    """If the SQLite indicators DB is missing (true on first HF Space boot —
    HF rejects binaries via plain git so we don't ship it in the image), pull
    it from the public GitHub copy. Idempotent."""
    db_path = Path(os.environ.get("SQLITE_PATH", "data/morocco.db"))
    if db_path.exists() and db_path.stat().st_size > 0:
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("morocco.db missing — fetching from %s", DB_DOWNLOAD_URL)
    import urllib.request
    with urllib.request.urlopen(DB_DOWNLOAD_URL, timeout=60) as resp:
        data = resp.read()
    db_path.write_bytes(data)
    logger.info("wrote %d bytes to %s", len(data), db_path)


@app.on_event("startup")
async def _warm_agent() -> None:
    """Boot-time: (1) make sure the indicators DB exists on disk, then
    (2) build the Vanna agent so the first user request doesn't pay the
    30–60s cold-start cost (sentence-transformers download, Chroma init,
    Vanna registration). Failures are logged but don't block startup —
    the agent will rebuild lazily on demand."""
    try:
        _ensure_db_present()
    except Exception as exc:  # noqa: BLE001
        logger.error("DB download failed: %s", exc)
    try:
        from backend.app.rag.vanna_client import get_agent
        get_agent()
        logger.info("agent warmed at startup")
    except Exception as exc:  # noqa: BLE001
        logger.warning("agent warm-up failed (will retry lazily): %s", exc)


@app.get("/api/health")
async def health() -> dict[str, str]:
    """Lightweight liveness probe — used by HF / Render to keep the box warm
    and by the frontend to ping before showing the chat."""
    return {"status": "ok"}


# ── Schemas ───────────────────────────────────────────────────────────────────


class HistoryTurn(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    history: list[HistoryTurn] = []
    mode: str | None = None  # "lookup" | "trend" | "compare" | "define" | "forecast"


class FeedbackRequest(BaseModel):
    conversation_id: str
    message_index: int
    question: str
    answer: str
    rating: str  # "up" | "down"
    comment: str = ""
    mode: str | None = None


class ChatResponse(BaseModel):
    text: str
    chart: dict | None = None
    cached: bool = False
    latency_s: float = 0.0


class CacheStats(BaseModel):
    entries: int
    total_hits: int
    avg_cold_latency_s: float


# ── Routes ───────────────────────────────────────────────────────────────────


@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    """Ask the Vanna 2.0 agent a question."""
    logger.info("chat[%s]: %s", req.mode or "default", req.question[:80])
    hist = [{"role": h.role, "content": h.content} for h in req.history] or None
    result = await _send_message_async(req.question, history=hist, mode=req.mode)

    text = _extract_clean_text(result)
    chart = _extract_chart(result)

    return ChatResponse(
        text=text,
        chart=chart,
        cached=result.get("_from_cache", False),
        latency_s=result.get("_latency_s", 0.0),
    )


FEEDBACK_PATH = Path(os.environ.get("FEEDBACK_PATH", "data/feedback.csv"))


@app.post("/api/feedback")
async def feedback_endpoint(req: FeedbackRequest):
    """Append a thumbs-up / thumbs-down rating to a CSV log.

    The CSV is the audit trail for thesis evaluation. Schema:
      timestamp_iso, conversation_id, message_index, mode, rating,
      question, answer, comment
    """
    import csv
    from datetime import datetime, timezone

    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not FEEDBACK_PATH.exists()
    with FEEDBACK_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow([
                "timestamp_iso", "conversation_id", "message_index",
                "mode", "rating", "question", "answer", "comment",
            ])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            req.conversation_id,
            req.message_index,
            req.mode or "",
            req.rating,
            req.question.replace("\n", " ").strip()[:500],
            req.answer.replace("\n", " ").strip()[:1500],
            req.comment.replace("\n", " ").strip()[:500],
        ])
    logger.info("feedback %s on %s/%d", req.rating, req.conversation_id, req.message_index)
    return {"ok": True}


@app.get("/api/cache", response_model=CacheStats)
async def cache_stats():
    """Return cache statistics."""
    stats = get_cache().stats()
    return CacheStats(**stats)


# ── Text extraction ──────────────────────────────────────────────────────────


def _extract_clean_text(result: dict) -> str:
    raw = result.get("raw_components", []) or []
    candidate_texts: list[str] = []
    for comp in raw:
        if not isinstance(comp, dict):
            continue
        rc = comp.get("rich_component") or {}
        if not isinstance(rc, dict):
            continue
        comp_type = str(rc.get("type", ""))
        if "text" not in comp_type.lower() and "TEXT" not in comp_type:
            continue
        sc = comp.get("simple_component") or {}
        text = sc.get("text", "") if isinstance(sc, dict) else ""
        text = text.strip()
        if not text:
            continue
        lower = text.lower()
        skip = [
            "processing your request", "tool completed successfully",
            "tool failed", "executing tools", "response complete",
            "results saved to file", "important: for visualize_data",
            "created visualization from", "year,value",
        ]
        if any(p in lower for p in skip):
            continue
        if re.match(r'^[\d\.,\s\n\r\-]+$', text):
            continue
        candidate_texts.append(text)

    return candidate_texts[-1].strip() if candidate_texts else ""


# ── Chart extraction ─────────────────────────────────────────────────────────


def _extract_chart(result: dict) -> dict | None:
    """Return Vanna's ChartComponent.data verbatim — it's already a Plotly JSON
    dict ({data: [...], layout: {...}}) that Plotly.js can render directly."""
    raw = result.get("raw_components", []) or []
    for comp in raw:
        if not isinstance(comp, dict):
            continue
        rc = comp.get("rich_component") or {}
        if not isinstance(rc, dict):
            continue
        if "chart" not in str(rc.get("type", "")).lower():
            continue
        data = rc.get("data") or {}
        if isinstance(data, dict) and data.get("data"):
            layout = data.get("layout") or {}
            if isinstance(layout, dict):
                layout.setdefault("template", "plotly_white")
                layout.setdefault("margin", {"l": 40, "r": 20, "t": 40, "b": 40})
                layout.setdefault("hovermode", "x unified")
                data["layout"] = layout
            return data
    return None


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.api.server:app", host="0.0.0.0", port=8080, reload=True)
