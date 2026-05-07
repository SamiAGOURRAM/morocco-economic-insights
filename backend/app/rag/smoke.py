"""
End-to-end backend smoke test.

Validates the full pipeline before committing to a UI:
  1. ETL has produced data/morocco.db
  2. Vanna 2.0 Agent boots with the configured LLM provider
  3. Agent can answer 5 sanity questions across all categories
  4. Each answer comes back with non-empty content (loose check — eval/run_eval.py is the strict version)

Usage:
    poetry run python -m backend.app.rag.smoke
    poetry run python -m backend.app.rag.smoke "Custom question here"
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent

DEFAULT_QUESTIONS = [
    ("lookup", "What was Morocco's GDP in 2022?"),
    ("aggregation", "Average inflation in Morocco over the last 10 years"),
    ("trend", "Show unemployment rate trend from 2015 to 2023"),
    ("multi_hop", "Compare GDP growth and population growth from 2015 to 2022"),
    ("methodology", "How is Morocco's unemployment rate defined?"),
]


def _check_db() -> None:
    """Verify the SQLite DB exists and has data."""
    db_path = Path(os.environ.get("SQLITE_PATH", ROOT / "data" / "morocco.db"))
    if not db_path.exists():
        print(f"❌ SQLite DB not found at {db_path}")
        print("   Run `python -m backend.app.etl.run` first.")
        sys.exit(1)

    conn = sqlite3.connect(str(db_path))
    n_indicators = conn.execute("SELECT COUNT(*) FROM indicators").fetchone()[0]
    n_obs = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    conn.close()

    if n_indicators == 0 or n_obs == 0:
        print(f"❌ DB at {db_path} is empty ({n_indicators} indicators, {n_obs} obs)")
        print("   Run `python -m backend.app.etl.run` to populate.")
        sys.exit(1)

    print(f"✅ DB OK: {n_indicators} indicators, {n_obs} observations at {db_path}")


def _check_api_key() -> None:
    """Verify the relevant API key is set for the chosen provider."""
    provider = os.environ.get("LLM_PROVIDER", "opencode_zen").lower()
    key_var = {
        "opencode_zen": "OPENCODE_ZEN_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "openai": "OPENAI_API_KEY",
        "custom": "LLM_API_KEY",
    }.get(provider, "OPENCODE_ZEN_API_KEY")

    if not os.environ.get(key_var):
        print(f"❌ Missing {key_var} for LLM_PROVIDER={provider!r}")
        print(f"   Add it to .env or export it in your shell.")
        sys.exit(1)
    print(f"✅ Provider OK: {provider} (key found in {key_var})")


def smoke(question: str | None = None) -> int:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )
    logger = logging.getLogger("smoke")

    _check_db()
    _check_api_key()

    # Import lazily so DB / API key checks fire first
    from backend.app.rag.vanna_client import chat, get_agent

    logger.info("Booting Vanna 2.0 Agent…")
    try:
        get_agent()
    except Exception as exc:
        logger.error("❌ Agent failed to boot: %s", exc)
        return 1
    logger.info("✅ Agent booted")

    questions = [("custom", question)] if question else DEFAULT_QUESTIONS

    failures = 0
    print("\n" + "═" * 70)
    print("  SMOKE TEST")
    print("═" * 70)

    for category, q in questions:
        print(f"\n[{category}] {q}")
        print("─" * 70)
        start = time.monotonic()
        try:
            response = chat(q)
            elapsed = time.monotonic() - start

            answer_text = ""
            if isinstance(response, dict):
                for msg in reversed(response.get("messages", []) or []):
                    if msg.get("role") == "assistant" and msg.get("content"):
                        answer_text = msg["content"]
                        break
                if not answer_text:
                    answer_text = response.get("text") or response.get("answer") or ""
            else:
                answer_text = str(response)

            if not answer_text.strip():
                print(f"⚠️  Empty answer ({elapsed:.1f}s)")
                failures += 1
                continue

            preview = answer_text[:300] + ("…" if len(answer_text) > 300 else "")
            print(f"✅ {elapsed:.1f}s")
            print(f"   {preview}")

        except Exception as exc:
            elapsed = time.monotonic() - start
            print(f"❌ {elapsed:.1f}s — {type(exc).__name__}: {exc}")
            failures += 1

    print("\n" + "═" * 70)
    if failures == 0:
        print(f"  ✅ ALL {len(questions)} SMOKE QUESTIONS PASSED")
    else:
        print(f"  ⚠️  {failures}/{len(questions)} FAILED — see output above")
    print("═" * 70 + "\n")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else None
    sys.exit(smoke(q))
