"""
ETL entrypoint: fetch World Bank data, seed SQLite, and save to data/morocco.db.

Usage:
    poetry run python -m app.etl.run
    poetry run python -m app.etl.run --skip-metadata   # skip metadata fetch (faster)
    poetry run python -m app.etl.run --dry-run          # preview without writing DB
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

# Ensure project root is on path
ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.etl.worldbank import (
    COUNTRY_CODE,
    INDICATOR_CATALOG,
    fetch_all_indicators,
    fetch_indicator_metadata,
)

DATA_DIR = ROOT / "data"
DB_PATH = os.environ.get("SQLITE_PATH", DATA_DIR / "morocco.db")
SCHEMA_PATH = Path(__file__).parent / "schema.sql"


def init_db(path: Path) -> sqlite3.Connection:
    """Initialise SQLite DB from schema.sql."""
    DATA_DIR.mkdir(exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_PATH.read_text())
    conn.commit()
    return conn


def upsert_indicators(conn: sqlite3.Connection) -> dict[str, int]:
    """Insert indicator catalog and return {code: id} mapping."""
    cur = conn.execute(
        "SELECT id, code FROM indicators"
    )
    existing = {row[1]: row[0] for row in cur.fetchall()}

    # Deduplicate catalog by code: keep the first occurrence (catalog order = priority)
    seen: set[str] = set()
    unique_entries: list[dict[str, str]] = []
    for entry in INDICATOR_CATALOG:
        if entry["code"] in seen:
            continue
        seen.add(entry["code"])
        unique_entries.append(entry)

    for entry in unique_entries:
        # Use INSERT OR REPLACE for idempotency — handles re-runs cleanly.
        if entry["code"] in existing:
            conn.execute(
                """
                UPDATE indicators
                SET name_en=?, name_fr=?, theme=?, unit=?, description=?
                WHERE code=?
                """,
                (
                    entry["name_en"],
                    entry.get("name_fr"),
                    entry["theme"],
                    entry["unit"],
                    entry["description"],
                    entry["code"],
                ),
            )
        else:
            id_cur = conn.execute("SELECT MAX(id) FROM indicators")
            next_id = (id_cur.fetchone()[0] or 0) + 1
            conn.execute(
                """
                INSERT INTO indicators (id, code, name_en, name_fr, theme, unit, description)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    next_id,
                    entry["code"],
                    entry["name_en"],
                    entry.get("name_fr"),
                    entry["theme"],
                    entry["unit"],
                    entry["description"],
                ),
            )
            existing[entry["code"]] = next_id  # track so subsequent dupes UPDATE

    conn.commit()
    cur = conn.execute("SELECT id, code FROM indicators")
    return {row[1]: row[0] for row in cur.fetchall()}


def load_observations(conn: sqlite3.Connection, code_to_id: dict[str, int]) -> pd.DataFrame:
    """Fetch WB data and load into the observations table."""
    df = fetch_all_indicators()

    rows = []
    for _, row in df.iterrows():
        code = row["indicator_code"]
        if code not in code_to_id:
            logging.warning("Indicator %s not in DB, skipping", code)
            continue
        rows.append(
            {
                "indicator_id": code_to_id[code],
                "year": int(row["year"]),
                "value": row["value"],
            }
        )

    obs_df = pd.DataFrame(rows)

    if obs_df.empty:
        logging.warning("No observations to load")
        return obs_df

    conn.executemany(
        """
        INSERT OR REPLACE INTO observations (indicator_id, year, value)
        VALUES (:indicator_id, :year, :value)
        """,
        obs_df.to_dict("records"),
    )
    conn.commit()
    logging.info("Loaded %d observations", len(obs_df))
    return obs_df


def fetch_and_save_metadata(out_dir: Path) -> None:
    """Fetch metadata JSON for each indicator and save to data/methodology/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for entry in INDICATOR_CATALOG:
        code = entry["code"]
        path = out_dir / f"{code}.json"
        if path.exists():
            continue  # Skip already-cached metadata
        try:
            meta = fetch_indicator_metadata(code)
            import json
            path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
            logging.info("Saved metadata: %s", code)
        except Exception as exc:
            logging.error("Failed metadata for %s: %s", code, exc)


def verify(conn: sqlite3.Connection) -> dict[str, int]:
    """Run sanity checks and return coverage stats."""
    cur = conn.execute("SELECT COUNT(*) FROM indicators")
    n_indicators = cur.fetchone()[0]

    cur = conn.execute("SELECT COUNT(*) FROM observations")
    n_obs = cur.fetchone()[0]

    cur = conn.execute(
        """
        SELECT COUNT(DISTINCT i.code)
        FROM indicators i
        JOIN observations o ON o.indicator_id = i.id
        WHERE o.year BETWEEN 2000 AND 2024
        """
    )
    covered = cur.fetchone()[0]

    top5_cur = conn.execute(
        """
        SELECT i.code, COUNT(o.year) as years
        FROM indicators i
        LEFT JOIN observations o ON o.indicator_id = i.id
        GROUP BY i.id
        ORDER BY years DESC
        LIMIT 5
        """
    )
    top5 = top5_cur.fetchall()

    stats = {
        "indicators": n_indicators,
        "observations": n_obs,
        "indicators_with_data": covered,
        "top5_codes": top5,
    }

    # Minimum coverage check (after dedup the catalog has ~42 unique codes)
    assert n_indicators >= 30, f"Expected ≥30 indicators, got {n_indicators}"
    assert n_obs > 500, f"Expected >500 observations, got {n_obs}"
    assert covered >= 25, f"Expected ≥25 indicators with 2000-2024 data, got {covered}"

    return stats


def run(dry_run: bool = False, skip_metadata: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if dry_run:
        df = fetch_all_indicators()
        print(df.describe())
        print(f"\nIndicators fetched: {df['indicator_code'].nunique()}")
        print(f"Total observations: {len(df)}")
        return

    conn = init_db(Path(DB_PATH))
    logging.info("DB initialized at %s", DB_PATH)

    code_to_id = upsert_indicators(conn)
    logging.info("Indicators upserted: %d", len(code_to_id))

    obs_df = load_observations(conn, code_to_id)

    if not skip_metadata:
        meta_dir = Path(os.environ.get("METHODOLOGY_DATA_PATH", DATA_DIR / "methodology"))
        fetch_and_save_metadata(meta_dir)

    stats = verify(conn)
    logging.info("=== Verification Stats ===")
    logging.info("Indicators in DB:         %d", stats["indicators"])
    logging.info("Observations in DB:       %d", stats["observations"])
    logging.info("Indicators with data:     %d", stats["indicators_with_data"])
    logging.info("Top-5 by year count:")
    for code, years in stats["top5_codes"]:
        logging.info("  %s — %d years", code, years)

    conn.close()
    logging.info("ETL complete.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-metadata", action="store_true")
    args = parser.parse_args()
    run(dry_run=args.dry_run, skip_metadata=args.skip_metadata)
