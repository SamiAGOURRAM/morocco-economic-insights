"""
Persistent question→answer cache for the Vanna agent.

Why this exists
───────────────
Each agent call costs 5–15s (LLM round-trips dominate). For a thesis demo where
the same questions are asked repeatedly (sample buttons, judge demos, replays),
we cache the full response on disk so identical questions return in <10 ms.

Design
──────
- SQLite single table at `data/qa_cache.sqlite` (own DB, separate from morocco.db)
- Key: SHA-256 of (model_id || normalized_question)
- Value: pickled response dict (text, raw_components, latency, cached_at, hits)
- TTL: configurable, default = no expiry (thesis demo data is static)
- Process-safe via SQLite WAL mode

Invalidation
────────────
- Bump `CACHE_VERSION` to invalidate everything (e.g. after schema change)
- `clear()` for manual flush
- `--no-cache` env var to bypass for benchmarking
"""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import sqlite3
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CACHE_VERSION = 2  # bump to invalidate the entire cache
CACHE_DISABLED = os.environ.get("VANNA_CACHE_DISABLED", "").lower() in ("1", "true", "yes")
CACHE_PATH = Path(os.environ.get("CACHE_PATH", "data/qa_cache.sqlite"))


def _normalize_question(q: str) -> str:
    """Lower-case, strip, collapse whitespace — so 'GDP 2022 ?' == 'gdp 2022?'."""
    return " ".join(q.lower().strip().split()).rstrip("?.! ")


def _key(model: str, question: str) -> str:
    """Deterministic cache key from (model, normalized_question, version)."""
    payload = f"v{CACHE_VERSION}|{model}|{_normalize_question(question)}".encode()
    return hashlib.sha256(payload).hexdigest()


class QACache:
    """SQLite-backed question→answer cache."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path or CACHE_PATH)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.path), timeout=5.0)
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        return self._conn

    def _init_schema(self) -> None:
        conn = self._connect()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS qa_cache (
                key         TEXT PRIMARY KEY,
                model       TEXT NOT NULL,
                question    TEXT NOT NULL,
                response    BLOB NOT NULL,    -- pickled dict
                latency_s   REAL,
                created_at  REAL NOT NULL,
                last_hit_at REAL,
                hit_count   INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS idx_cache_model ON qa_cache(model);
            CREATE INDEX IF NOT EXISTS idx_cache_created ON qa_cache(created_at);
            """
        )
        conn.commit()

    # ── Public API ──────────────────────────────────────────────────────────

    def get(self, model: str, question: str) -> dict[str, Any] | None:
        """Return cached response or None."""
        if CACHE_DISABLED:
            return None
        key = _key(model, question)
        conn = self._connect()
        row = conn.execute(
            "SELECT response FROM qa_cache WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        # Update hit stats (best-effort, no transaction)
        try:
            conn.execute(
                "UPDATE qa_cache SET last_hit_at = ?, hit_count = hit_count + 1 WHERE key = ?",
                (time.time(), key),
            )
            conn.commit()
        except sqlite3.Error as exc:
            logger.warning("Cache hit-stats update failed: %s", exc)
        try:
            response: dict[str, Any] = pickle.loads(row[0])
        except (pickle.UnpicklingError, EOFError) as exc:
            logger.warning("Cache entry %s corrupt, evicting: %s", key[:8], exc)
            self.evict(model, question)
            return None
        response["_from_cache"] = True
        return response

    def set(
        self,
        model: str,
        question: str,
        response: dict[str, Any],
        latency_s: float = 0.0,
    ) -> None:
        """Store a response (overwrites existing)."""
        if CACHE_DISABLED:
            return
        # Strip the in-memory components list — only keep the serialisable bits
        slim = {
            "text": response.get("text", ""),
            "messages": response.get("messages", []),
            "raw_components": response.get("raw_components", []),
            "_from_cache": False,
        }
        key = _key(model, question)
        conn = self._connect()
        conn.execute(
            """
            INSERT OR REPLACE INTO qa_cache
                (key, model, question, response, latency_s, created_at, hit_count)
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            (key, model, question, pickle.dumps(slim), latency_s, time.time()),
        )
        conn.commit()

    def evict(self, model: str, question: str) -> None:
        """Remove a single cached entry."""
        conn = self._connect()
        conn.execute("DELETE FROM qa_cache WHERE key = ?", (_key(model, question),))
        conn.commit()

    def clear(self) -> int:
        """Wipe the entire cache. Returns rows removed."""
        conn = self._connect()
        cur = conn.execute("DELETE FROM qa_cache")
        conn.commit()
        return cur.rowcount or 0

    def stats(self) -> dict[str, Any]:
        """Return cache stats for inspection."""
        conn = self._connect()
        row = conn.execute(
            """
            SELECT COUNT(*) AS n, COALESCE(SUM(hit_count), 0) AS total_hits,
                   COALESCE(AVG(latency_s), 0) AS avg_latency_s
            FROM qa_cache
            """
        ).fetchone()
        return {
            "entries": row[0],
            "total_hits": row[1],
            "avg_cold_latency_s": round(row[2], 2),
        }

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None


# ── Module-level singleton ──────────────────────────────────────────────────

_cache: QACache | None = None


def get_cache() -> QACache:
    global _cache
    if _cache is None:
        _cache = QACache()
    return _cache
