"""SQL safety guard — SELECT-only, row-cap, timeout."""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path
from typing import Any

_allowed_prefixes = frozenset({"SELECT", "WITH", "EXPLAIN"})
_forbidden = {"INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE", "REPLACE", "GRANT", "REVOKE"}


def is_safe_sql(sql: str) -> bool:
    """Return True only for read-only SELECT/WITH/EXPLAIN queries."""
    normalized = sql.strip().upper()
    if not any(normalized.startswith(p) for p in _allowed_prefixes):
        return False
    sql_upper = sql.upper()
    return not any(kw in sql_upper for kw in _forbidden)


def validate_identifier(name: str) -> bool:
    """Ensure an identifier is safe for inclusion in a SQL statement."""
    return bool(re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name))


class SafeConnection:
    """Thread-unsafe read-only SQLite connection with row cap and timeout."""

    def __init__(
        self,
        path: Path,
        *,
        row_cap: int = 10_000,
        timeout: float = 5.0,
    ) -> None:
        self.path = Path(path)
        self.row_cap = row_cap
        self.timeout = timeout
        self._conn: sqlite3.Connection | None = None

    def _ensure(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.path), timeout=self.timeout)
            # Enforce read-only just in case
            self._conn.execute("PRAGMA query_only = ON")
        return self._conn

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        if not is_safe_sql(sql):
            raise ValueError(f"Forbidden SQL: {sql!r}")
        if "LIMIT" not in sql.upper():
            sql = f"{sql} LIMIT {self.row_cap}"
        conn = self._ensure()
        start = time.monotonic()
        try:
            cur = conn.execute(sql, params)
            rows = cur.fetchall()
        finally:
            cur.close()
        elapsed = time.monotonic() - start
        if elapsed > self.timeout:
            raise TimeoutError(f"Query took {elapsed:.1f}s > {self.timeout}s limit")
        return rows

    def get_table_columns(self, table: str) -> list[dict[str, Any]]:
        if not validate_identifier(table):
            raise ValueError(f"Invalid table name: {table!r}")
        conn = self._ensure()
        cur = conn.execute(f"PRAGMA table_info({table})")
        return [
            {"name": r[1], "type": r[2] or "TEXT", "nullable": not bool(r[3]), "default": r[4] or ""}
            for r in cur.fetchall()
        ]

    def get_sample_rows(self, table: str, limit: int = 5) -> list[dict[str, Any]]:
        if not validate_identifier(table):
            raise ValueError(f"Invalid table name: {table!r}")
        conn = self._ensure()
        cur = conn.execute(f"SELECT * FROM {table} LIMIT {limit}")
        cols = [r[0] for r in cur.description or ()]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "SafeConnection":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
