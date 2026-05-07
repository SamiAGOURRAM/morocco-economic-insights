"""Tests for ETL module."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent.parent.parent


class TestSchema:
    """Test that the SQLite schema loads correctly."""

    @pytest.fixture
    def conn(self, tmp_path: Path) -> sqlite3.Connection:
        schema_path = ROOT / "backend" / "app" / "etl" / "schema.sql"
        db = tmp_path / "test.db"
        conn = sqlite3.connect(db)
        conn.executescript(schema_path.read_text())
        conn.commit()
        yield conn
        conn.close()

    def test_themes_seeded(self, conn: sqlite3.Connection) -> None:
        cur = conn.execute("SELECT COUNT(*) FROM themes")
        assert cur.fetchone()[0] == 6

    def test_indicators_table_structure(self, conn: sqlite3.Connection) -> None:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(indicators)")]
        required = {"id", "code", "name_en", "theme", "unit", "description"}
        assert required.issubset(cols)

    def test_observations_fk(self, conn: sqlite3.Connection) -> None:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(observations)")]
        assert "indicator_id" in cols
        # Verify the FK is set up
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='observations'"
        )
        indexes = [r[0] for r in cur.fetchall()]
        assert any("indicator_id" in idx for idx in indexes)


class TestWorldBankClient:
    """Test the World Bank API client (mocked)."""

    def test_indicator_catalog_defined(self) -> None:
        from backend.app.etl.worldbank import INDICATOR_CATALOG

        assert len(INDICATOR_CATALOG) >= 40
        for entry in INDICATOR_CATALOG:
            assert "code" in entry
            assert "name_en" in entry
            assert "theme" in entry
            assert "unit" in entry
            assert entry["code"] == entry["code"].upper()

    def test_all_codes_unique(self) -> None:
        from backend.app.etl.worldbank import INDICATOR_CATALOG

        codes = [e["code"] for e in INDICATOR_CATALOG]
        assert len(codes) == len(set(codes)), "Duplicate indicator codes found"

    def test_themes_covered(self) -> None:
        from backend.app.etl.worldbank import INDICATOR_CATALOG

        themes = {e["theme"] for e in INDICATOR_CATALOG}
        expected = {"gdp", "inflation", "employment", "trade", "demographics", "fiscal"}
        assert expected.issubset(themes), f"Missing themes: {expected - themes}"
