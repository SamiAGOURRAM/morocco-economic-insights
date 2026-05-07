"""
Vanna 2.0 Agent for Moroccan economic indicators.

Architecture:
  Chainlit UI → Vanna 2.0 Agent (ReAct tool loop)
                ├─ RunSqlTool (SafeSqliteRunner → morocco.db)
                ├─ VisualizeDataTool (Plotly charts from query results)
                └─ ChromaAgentMemory (conversation history + training)

LLM: OpenAILlmService with OpenRouter base_url (DeepSeek-v3)
Memory: ChromaAgentMemory with sentence-transformers embeddings
"""

from __future__ import annotations

import logging
import os
import sqlite3
import time as _time
import uuid
from pathlib import Path
from typing import Any, Optional, Type

import pandas as pd
from pydantic import BaseModel, Field

from vanna import Agent, AgentConfig, DefaultSystemPromptBuilder
from vanna.core.registry import ToolRegistry
from vanna.core.tool import Tool, ToolContext, ToolResult
from vanna.core.user import UserResolver, User, RequestContext
from vanna.components import (
    UiComponent,
    SimpleTextComponent,
    RichTextComponent,
    ChartComponent,
)
from vanna.integrations.openai import OpenAILlmService
from vanna.integrations.sqlite import SqliteRunner
from vanna.integrations.chromadb import (
    ChromaAgentMemory,
    create_sentence_transformer_embedding_function,
)
from vanna.tools import RunSqlTool, VisualizeDataTool
from vanna.tools.file_system import LocalFileSystem
from vanna.capabilities.sql_runner import SqlRunner

from backend.app.rag.cache import get_cache
from backend.app.rag import forecast as forecast_mod

logger = logging.getLogger(__name__)

# ── Cache singleton ─────────────────────────────────────────────────────────
# Moved here so both chat() and _send_message_async() share the same instance.
_qa_cache = get_cache()

# ── Config from env ────────────────────────────────────────────────────────────
#
# Provider selection — pick ONE by setting LLM_PROVIDER:
#   - "openrouter" (default): set OPENROUTER_API_KEY
#   - "opencode_zen":          set OPENCODE_ZEN_API_KEY (free models available!)
#   - "openai":                set OPENAI_API_KEY
#   - "custom":                set LLM_BASE_URL + LLM_API_KEY directly
#
# All three use OpenAILlmService under the hood (OpenAI-compatible endpoint).

DB_PATH = Path(os.environ.get("SQLITE_PATH", "data/morocco.db"))
CHROMA_PATH = Path(os.environ.get("CHROMA_PATH", "data/chroma_db"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_PROVIDER = os.environ.get("LLM_PROVIDER", "opencode_zen").lower()


# ── System prompt (grounds the agent in the Morocco WB schema) ───────────────

MOROCCO_BASE_PROMPT = """You are a data analyst answering questions about MOROCCO's economy.

The ONLY data source is a SQLite database (`data/morocco.db`) containing World Bank
indicators for Morocco (country code MAR). You MUST query this database via the
`run_sql` tool — never invent numbers and never ask the user for the country.

# Database schema (SQLite)

```sql
CREATE TABLE indicators (
    id              INTEGER PRIMARY KEY,
    code            TEXT UNIQUE,         -- e.g. 'NY.GDP.MKTP.CD'
    name_en         TEXT,                -- e.g. 'GDP (Current US$)'
    name_fr         TEXT,
    theme           TEXT,                -- 'gdp' | 'inflation' | 'employment'
                                          -- 'trade' | 'demographics' | 'fiscal'
    unit            TEXT,                -- 'USD' | '%' | 'persons' | 'index'
    description     TEXT
);

CREATE TABLE observations (
    id              INTEGER PRIMARY KEY,
    indicator_id   INTEGER REFERENCES indicators(id),
    year            INTEGER,             -- 2000–2024
    value           REAL
);

CREATE TABLE themes (
    theme_id        INTEGER PRIMARY KEY,
    label           TEXT,
    label_fr        TEXT
);
```

# Key indicator codes
- `NY.GDP.MKTP.CD`     — GDP, current US$
- `NY.GDP.MKTP.KD.ZG`  — GDP growth, annual %
- `NY.GDP.PCAP.CD`     — GDP per capita, current US$
- `FP.CPI.TOTL.ZG`     — Inflation, consumer prices, annual %
- `FP.CPI.TOTL`        — CPI index (2010 = 100)
- `SL.UEM.TOTL.ZS`     — Unemployment rate, % of labour force
- `SP.POP.TOTL`        — Total population
- `SP.POP.GROW`        — Population growth, annual %
- `BN.CAB.XOKA.GD.ZS`  — Current account balance, % of GDP
- `NE.EXP.GNFS.CD`     — Exports of goods & services, current US$
- `NE.IMP.GNFS.CD`     — Imports of goods & services, current US$
- `GC.XPN.TOTL.GD.ZS`  — Government expenditure, % of GDP
- `SI.POV.GINI`        — Gini index

# Query patterns

Lookup a single value:
```sql
SELECT o.year, o.value
FROM observations o JOIN indicators i ON i.id = o.indicator_id
WHERE i.code = 'NY.GDP.MKTP.CD' AND o.year = 2022;
```

Time series for charting:
```sql
SELECT o.year, o.value
FROM observations o JOIN indicators i ON i.id = o.indicator_id
WHERE i.code = 'SL.UEM.TOTL.ZS' AND o.year BETWEEN 2015 AND 2023
ORDER BY o.year;
```

Multi-indicator comparison:
```sql
SELECT i.code, o.year, o.value
FROM observations o JOIN indicators i ON i.id = o.indicator_id
WHERE i.code IN ('NY.GDP.MKTP.KD.ZG', 'SP.POP.GROW')
  AND o.year BETWEEN 2015 AND 2022
ORDER BY i.code, o.year;
```

# Operating rules

1. NEVER ask the user "which country?" — the answer is always Morocco.
2. NEVER ask the user "which measure?" without first attempting a `run_sql` query
   with the most common interpretation. Most users want the World Bank's
   primary measure (e.g. GDP current US$, CPI annual %, ILO unemployment %).
3. After each `run_sql` call, write a brief natural-language answer that
   includes the indicator code in brackets, e.g. `[NY.GDP.MKTP.CD, 2022]`.
4. **VISUALIZATION RULE (MANDATORY):** Whenever a `run_sql` query returns
   2 or more rows, you MUST immediately call `visualize_data` using the exact
   filename printed by run_sql (e.g. `query_results_<id>.csv`). This applies
   to ALL trend, comparison, time-series, ranking, and breakdown questions.
   Skip visualization ONLY for true single-value lookups (1 row × 1 metric).
   The user expects charts — do not summarise multi-row data without one.
5. Numeric answers should include the unit (USD, %, persons, …).
6. If a query returns no rows, the indicator is missing — say so honestly,
   don't guess.
7. The `run_sql` tool takes ONE argument named exactly `sql`. Pass a single
   SQL statement WITHOUT a trailing semicolon. NEVER chain multiple statements.
8. If a tool call returns an error, read the error and FIX your SQL — don't
   repeat the same broken call.

# Out-of-scope questions (general knowledge fallback)

If the question genuinely cannot be answered from the World Bank indicator
database — definitions, methodology, history, geopolitics, "who is X",
"what does Y mean" — answer briefly from general knowledge, BUT you MUST
prefix the answer with the following blockquote on its own line:

> General knowledge — not from the World Bank dataset.

Do NOT fabricate numerical values under the general-knowledge banner. Numbers
must always come from `run_sql`. If the user asks for a number we don't have,
say so honestly.
"""


# ── Mode-specific directives ─────────────────────────────────────────────────
# Each mode prepends a short directive to the user's question, biasing the
# agent toward a particular answer shape without changing the base schema
# grounding.

MODE_DIRECTIVES: dict[str, str] = {
    "lookup": (
        "[Mode: Lookup] The user wants a single value or short factual answer. "
        "Run one focused SQL query and return the number with its unit and "
        "indicator code. Do NOT call visualize_data for a single value."
    ),
    "trend": (
        "[Mode: Trend] The user wants to see how an indicator evolves over time. "
        "Pull the time-series via run_sql, return a markdown table of the values, "
        "then call visualize_data so the user sees the trend line."
    ),
    "compare": (
        "[Mode: Compare] The user wants to compare two or more indicators. "
        "You MUST call the `compare_indicators` tool with the list of indicator "
        "codes — do NOT use run_sql + visualize_data, because those produce a "
        "single-trace chart that loses the per-indicator legend.\n\n"
        "**Chart layout.** The tool also accepts a `layout` argument: "
        "'combined' = shared y-axis (use when the user said 'in one plot' / "
        "'same plot' / 'overlay' / 'together'); 'separate' = stacked subplots "
        "(use when the user said 'separate plots' / 'side by side' / 'one chart "
        "each'); 'auto' (default) = picks from scale disparity. When the user "
        "didn't specify, omit the argument and let the tool decide.\n\n"
        "After `compare_indicators` returns, your answer text MUST contain, "
        "in this exact order:\n"
        "  1. A short opening sentence naming the two/three indicators and "
        "     the time range.\n"
        "  2. A markdown table that re-states the values returned by the tool "
        "     (one row per year, one column per indicator code).\n"
        "  3. A '**Key observations:**' section with 3–5 bullet points "
        "     interpreting the comparison (peaks, troughs, divergences, COVID "
        "     effects, per-capita implications, etc.).\n\n"
        "Do NOT call visualize_data afterwards — the chart is already attached "
        "to the tool result."
    ),
    "define": (
        "[Mode: Define] The user wants the methodology, definition, or context "
        "of an indicator. Answer from the indicator's `description` column if "
        "available (SELECT description FROM indicators WHERE code=...). If the "
        "question is purely conceptual, answer from general knowledge with the "
        "required blockquote prefix. No charts."
    ),
    "forecast": (
        "[Mode: Forecast] The user wants to project one or more indicators into "
        "the future. You MUST use the `forecast_indicator` tool — do NOT "
        "extrapolate values yourself, and do NOT call `visualize_data` "
        "afterwards (the tool already attaches a chart).\n\n"
        "**Multiple indicators in a single call.** When the user asks to "
        "forecast 2+ indicators (including follow-ups like 'now forecast both' "
        "or 'forecast these too'), pass ALL the codes to ONE call:\n"
        "  forecast_indicator(indicator_codes=['NY.GDP.MKTP.KD.ZG', 'SP.POP.GROW'])\n"
        "Do NOT make separate calls per indicator — the tool plots them all "
        "together with one colour per indicator.\n\n"
        "Default method is 'auto' (the tool picks ETS or ARIMA per series from "
        "its shape). Pass an explicit method only if the user requests one: "
        "'ets', 'holt', 'arima', or 'linear'.\n\n"
        "**Chart layout for multi-indicator forecasts.** The tool also accepts "
        "a `layout` argument:\n"
        "  - 'combined' = one shared y-axis. Pass this when the user said "
        "'in one plot', 'same plot', 'on top of each other', 'overlay', or "
        "'together'.\n"
        "  - 'separate' = stacked vertical subplots, one per indicator. Pass "
        "this when the user said 'separate plots', 'different plots', "
        "'side by side', or 'one chart each'.\n"
        "  - 'auto' (default) = the tool decides from scale disparity. Use "
        "this when the user did NOT specify a layout preference.\n\n"
        "Your final answer text MUST contain, in this order:\n"
        "  1. The blockquote: `> Projection — fitted with a statistical "
        "time-series model (method shown). Indicative only.`\n"
        "  2. The full markdown table the tool returned (re-state it verbatim).\n"
        "  3. A '**Key observations:**' bulleted list — one bullet per "
        "indicator, naming the model used and reporting the 95% CI for the "
        "final projected year."
    ),
}


def _apply_mode(question: str, mode: str | None) -> str:
    """Prepend the mode directive (if any) to the user's question."""
    if not mode:
        return question
    directive = MODE_DIRECTIVES.get(mode.lower())
    if not directive:
        return question
    return f"{directive}\n\n{question}"


def _resolve_llm_credentials() -> tuple[str, str, str]:
    """
    Resolve (api_key, base_url, default_model) from env based on LLM_PROVIDER.
    Allows overriding default model via SQL_MODEL.
    """
    if _PROVIDER == "opencode_zen":
        api_key = os.environ.get("OPENCODE_ZEN_API_KEY", "")
        base_url = os.environ.get("OPENCODE_ZEN_BASE_URL", "https://opencode.ai/zen/v1")
        # Verified 2026-05-07 against the Morocco WB database:
        #   ✅ minimax-m2.5-free                — free, supports OpenAI-compatible token caching
        #   ✅ nemotron-3-super-free           — NVIDIA, free, 5/5 smoke questions correct
        #   ⚠️  minimax-m2.7 ($0.30/$1.20)     — paid, insufficient credits at time of testing
        #   ⚠️  gpt-5-nano (FREE)              — over-clarifies, hallucinates schema
        #   ⚠️  big-pickle (FREE)               — works but variable quality
        default_model = "minimax-m2.5-free"
    elif _PROVIDER == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        default_model = "gpt-4o-mini"
    elif _PROVIDER == "custom":
        api_key = os.environ.get("LLM_API_KEY", "")
        base_url = os.environ.get("LLM_BASE_URL", "")
        default_model = os.environ.get("LLM_DEFAULT_MODEL", "gpt-4o-mini")
    else:  # openrouter (default)
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        default_model = "deepseek/deepseek-v3"

    model = os.environ.get("SQL_MODEL", default_model)
    return api_key, base_url, model


API_KEY, BASE_URL, SQL_MODEL = _resolve_llm_credentials()


# ── Safe read-only SQLite runner ───────────────────────────────────────────────

def _read_only_connection(database_path: str) -> sqlite3.Connection:
    """Open the SQLite database in read-only mode via URI flags.

    Even if the verb filter ever lets a non-SELECT slip through, the underlying
    OS-level file mode rejects writes. Defense in depth.
    """
    abs_path = Path(database_path).resolve().as_posix()
    uri = f"file:{abs_path}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


class SafeSqliteRunner(SqlRunner):
    """
    Read-only SQLite runner.

    Three layers of protection:
      1. OS-level: connection opened with `mode=ro` URI — writes are rejected
         by SQLite itself, regardless of what SQL we hand it.
      2. Verb filter: blocks INSERT/UPDATE/DELETE/DROP/etc. before execution.
      3. LIMIT cap: auto-appends LIMIT to prevent runaway result sets.
    """

    _forbidden = frozenset({
        "INSERT", "UPDATE", "DELETE", "DROP", "ALTER",
        "CREATE", "TRUNCATE", "REPLACE", "GRANT", "REVOKE",
    })

    def __init__(self, database_path: str, row_cap: int = 10_000) -> None:
        self.database_path = database_path
        self._row_cap = row_cap

    async def run_sql(self, args: Any, context: Any) -> pd.DataFrame:
        sql = getattr(args, "sql", "") or ""
        sql = sql.strip().rstrip(";").strip()
        if ";" in sql:
            parts = [p.strip() for p in sql.split(";") if p.strip()]
            sql = parts[0] if parts else sql
        normalized = sql.upper()
        if any(normalized.startswith(k) for k in self._forbidden):
            raise PermissionError(f"Forbidden SQL operation: {sql[:40]!r}")
        if "LIMIT" not in normalized:
            sql = f"{sql} LIMIT {self._row_cap}"
        args.sql = sql

        conn = _read_only_connection(self.database_path)
        try:
            cur = conn.cursor()
            cur.execute(sql)
            rows = cur.fetchall()
            if not rows:
                return pd.DataFrame()
            return pd.DataFrame([dict(r) for r in rows])
        finally:
            conn.close()


# ── Forecast tool (real statistical model, not LLM extrapolation) ───────────


class CompareIndicatorsArgs(BaseModel):
    indicator_codes: list[str] = Field(
        description=(
            "List of 2–5 World Bank indicator codes to compare on the same chart, "
            "e.g. ['NY.GDP.MKTP.KD.ZG', 'SP.POP.GROW']."
        ),
    )
    year_min: int = Field(default=2010, description="First year, inclusive.")
    year_max: int = Field(default=2024, description="Last year, inclusive.")
    chart_type: str = Field(
        default="line",
        description="'line' (time series, default) or 'bar' (grouped bars).",
    )
    layout: str = Field(
        default="auto",
        description=(
            "'combined' = one shared y-axis (use when scales are similar or the "
            "user said 'in one plot'); 'separate' = stacked subplots, one row "
            "per indicator (use when scales differ wildly or the user said "
            "'separate plots'); 'auto' (default) = picks from scale disparity."
        ),
    )


class CompareIndicatorsTool(Tool[CompareIndicatorsArgs]):
    """Compare multiple WB indicators on one chart with one trace per indicator."""

    _PALETTE = ["#111111", "#9F2F2D", "#1F6C9F", "#346538", "#956400"]

    def __init__(self, database_path: str) -> None:
        self.database_path = database_path

    @property
    def name(self) -> str:
        return "compare_indicators"

    @property
    def description(self) -> str:
        return (
            "Compare 2–5 Morocco WB indicators on a single chart. Use this "
            "INSTEAD of run_sql + visualize_data when the user asks to compare, "
            "contrast, or plot multiple indicators together. Emits a multi-trace "
            "line or grouped-bar chart with a legend, one colour per indicator."
        )

    def get_args_schema(self) -> Type[CompareIndicatorsArgs]:
        return CompareIndicatorsArgs

    async def execute(
        self, context: ToolContext, args: CompareIndicatorsArgs
    ) -> ToolResult:
        try:
            codes = [c.strip() for c in args.indicator_codes if c.strip()][:5]
            if len(codes) < 2:
                return ToolResult(
                    success=False,
                    result_for_llm="compare_indicators needs at least 2 codes.",
                    ui_component=UiComponent(
                        rich_component=RichTextComponent(
                            content="Compare needs ≥2 indicators",
                            markdown=False,
                        ),
                        simple_component=SimpleTextComponent(
                            text="Compare needs ≥2 indicators"
                        ),
                    ),
                )

            placeholders = ",".join("?" for _ in codes)
            conn = _read_only_connection(self.database_path)
            try:
                df = pd.read_sql_query(
                    f"""
                    SELECT i.code AS code, i.name_en AS name, i.unit AS unit,
                           o.year AS year, o.value AS value
                    FROM observations o
                    JOIN indicators i ON i.id = o.indicator_id
                    WHERE i.code IN ({placeholders})
                      AND o.year BETWEEN ? AND ?
                    ORDER BY i.code, o.year
                    """,
                    conn,
                    params=(*codes, args.year_min, args.year_max),
                )
            finally:
                conn.close()

            if df.empty:
                return ToolResult(
                    success=False,
                    result_for_llm=f"No observations found for {codes} in "
                                   f"{args.year_min}–{args.year_max}.",
                    ui_component=UiComponent(
                        rich_component=RichTextComponent(
                            content="No data for that selection.",
                            markdown=False,
                        ),
                        simple_component=SimpleTextComponent(text="No data"),
                    ),
                )

            chart_type = args.chart_type if args.chart_type in ("line", "bar") else "line"
            layout_requested = args.layout if args.layout in ("auto", "combined", "separate") else "auto"
            layout_mode = self._resolve_compare_layout(df, codes, layout_requested)
            chart_dict = self._build_compare_chart(df, chart_type, layout_mode)

            # Markdown summary table (wide format)
            wide = df.pivot_table(
                index="year", columns="code", values="value", aggfunc="first"
            ).reset_index()
            md_lines = ["| Year | " + " | ".join(codes) + " |"]
            md_lines.append("|------|" + "|".join(["------:"] * len(codes)) + "|")
            for _, row in wide.iterrows():
                cells = [f"{int(row['year'])}"]
                for code in codes:
                    val = row.get(code)
                    cells.append(f"{val:.2f}" if pd.notna(val) else "—")
                md_lines.append("| " + " | ".join(cells) + " |")

            summary = (
                f"**Comparison — {', '.join(codes)}** "
                f"({args.year_min}–{args.year_max}, {chart_type} chart)\n\n"
                + "\n".join(md_lines)
                + "\n\n_Do NOT call visualize_data — the comparison chart is "
                f"already attached to this tool result._"
            )

            return ToolResult(
                success=True,
                result_for_llm=summary,
                ui_component=UiComponent(
                    rich_component=ChartComponent(
                        chart_type="plotly",
                        data=chart_dict,
                        title="Indicator comparison",
                        config={"codes": codes, "type": chart_type},
                    ),
                    simple_component=SimpleTextComponent(text=summary),
                ),
                metadata={
                    "indicator_codes": codes,
                    "chart_type": chart_type,
                    "rows": len(df),
                    "layout": layout_mode,
                    "layout_requested": layout_requested,
                },
            )

        except Exception as exc:
            logger.exception("compare_indicators failed")
            return ToolResult(
                success=False,
                result_for_llm=f"Compare failed: {type(exc).__name__}: {exc}.",
                ui_component=UiComponent(
                    rich_component=RichTextComponent(
                        content=f"Compare error: {exc}",
                        markdown=False,
                    ),
                    simple_component=SimpleTextComponent(text=f"Error: {exc}"),
                ),
                metadata={"error_type": "compare_error"},
            )

    @staticmethod
    def _resolve_compare_layout(df: pd.DataFrame, codes: list[str], requested: str) -> str:
        if requested in ("combined", "separate"):
            return requested
        if len(codes) <= 1:
            return "combined"
        magnitudes: list[float] = []
        sign_signals: list[bool] = []
        for code in codes:
            vals = df[df["code"] == code]["value"].astype(float)
            magnitudes.append(float(vals.abs().max() or 0.0))
            sign_signals.append(bool((vals < 0).any()))
        if not magnitudes or min(magnitudes) <= 0:
            return "separate" if max(magnitudes) > 0 else "combined"
        scale_ratio = max(magnitudes) / min(magnitudes)
        sign_clash = any(sign_signals) and not all(sign_signals)
        if scale_ratio > 5.0 or sign_clash:
            return "separate"
        return "combined"

    @classmethod
    def _build_compare_chart(
        cls,
        df: pd.DataFrame,
        chart_type: str,
        layout_mode: str = "combined",
    ) -> dict[str, Any]:
        codes_in_order: list[str] = list(dict.fromkeys(df["code"].tolist()))
        if layout_mode == "separate" and len(codes_in_order) > 1:
            return cls._build_compare_separate(df, codes_in_order, chart_type)
        return cls._build_compare_combined(df, codes_in_order, chart_type)

    @classmethod
    def _build_compare_combined(
        cls,
        df: pd.DataFrame,
        codes_in_order: list[str],
        chart_type: str,
    ) -> dict[str, Any]:
        traces: list[dict[str, Any]] = []
        for i, code in enumerate(codes_in_order):
            sub = df[df["code"] == code].sort_values("year")
            color = cls._PALETTE[i % len(cls._PALETTE)]
            name_part = sub["name"].iloc[0] if "name" in sub.columns else code
            display_name = f"{code} — {name_part}" if name_part and name_part != code else code
            if chart_type == "bar":
                traces.append({
                    "type": "bar",
                    "x": sub["year"].astype(int).tolist(),
                    "y": sub["value"].astype(float).tolist(),
                    "name": display_name,
                    "marker": {"color": color},
                    "hovertemplate": "%{x}: <b>%{y:,.2f}</b><extra>" + code + "</extra>",
                })
            else:
                traces.append({
                    "type": "scatter",
                    "mode": "lines+markers",
                    "x": sub["year"].astype(int).tolist(),
                    "y": sub["value"].astype(float).tolist(),
                    "name": display_name,
                    "line": {"color": color, "width": 2.25, "shape": "spline", "smoothing": 0.6},
                    "marker": {"color": color, "size": 6},
                    "hovertemplate": "%{x}: <b>%{y:,.2f}</b><extra>" + code + "</extra>",
                })
        layout: dict[str, Any] = {
            "title": {
                "text": " · ".join(codes_in_order),
                "font": {"size": 14, "color": "#111111"},
                "x": 0.02,
                "xanchor": "left",
            },
            "xaxis": {
                "title": {"text": "Year", "font": {"size": 11, "color": "#787774"}},
                "type": "linear",
                "tickmode": "linear",
                "dtick": 1,
            },
            "yaxis": {
                "title": {"text": "Value", "font": {"size": 11, "color": "#787774"}},
            },
            "showlegend": True,
            "legend": {"orientation": "h", "y": -0.22, "x": 0, "xanchor": "left"},
            "barmode": "group" if chart_type == "bar" else None,
        }
        return {"data": traces, "layout": layout}

    @classmethod
    def _build_compare_separate(
        cls,
        df: pd.DataFrame,
        codes_in_order: list[str],
        chart_type: str,
    ) -> dict[str, Any]:
        n = len(codes_in_order)
        gap = 0.06
        height_each = (1.0 - gap * (n - 1)) / n
        layout: dict[str, Any] = {
            "title": {
                "text": " · ".join(codes_in_order),
                "font": {"size": 14, "color": "#111111"},
                "x": 0.02,
                "xanchor": "left",
            },
            "showlegend": True,
            "legend": {"orientation": "h", "y": -0.18, "x": 0, "xanchor": "left"},
        }
        traces: list[dict[str, Any]] = []
        for i, code in enumerate(codes_in_order):
            sub = df[df["code"] == code].sort_values("year")
            color = cls._PALETTE[i % len(cls._PALETTE)]
            name_part = sub["name"].iloc[0] if "name" in sub.columns else code
            display_name = f"{code} — {name_part}" if name_part and name_part != code else code
            x_id = "x" if i == 0 else f"x{i + 1}"
            y_id = "y" if i == 0 else f"y{i + 1}"
            top = 1.0 - i * (height_each + gap)
            bottom = top - height_each
            is_last = i == n - 1
            x_key = "xaxis" if i == 0 else f"xaxis{i + 1}"
            y_key = "yaxis" if i == 0 else f"yaxis{i + 1}"

            if chart_type == "bar":
                traces.append({
                    "type": "bar",
                    "x": sub["year"].astype(int).tolist(),
                    "y": sub["value"].astype(float).tolist(),
                    "name": display_name,
                    "xaxis": x_id,
                    "yaxis": y_id,
                    "marker": {"color": color},
                    "hovertemplate": "%{x}: <b>%{y:,.2f}</b><extra>" + code + "</extra>",
                })
            else:
                traces.append({
                    "type": "scatter",
                    "mode": "lines+markers",
                    "x": sub["year"].astype(int).tolist(),
                    "y": sub["value"].astype(float).tolist(),
                    "name": display_name,
                    "xaxis": x_id,
                    "yaxis": y_id,
                    "line": {"color": color, "width": 2.25, "shape": "spline", "smoothing": 0.6},
                    "marker": {"color": color, "size": 6},
                    "hovertemplate": "%{x}: <b>%{y:,.2f}</b><extra>" + code + "</extra>",
                })

            layout[x_key] = {
                "title": (
                    {"text": "Year", "font": {"size": 11, "color": "#787774"}}
                    if is_last else None
                ),
                "anchor": y_id,
                "type": "linear",
                "tickmode": "linear",
                "dtick": 1,
                "showticklabels": is_last,
                "matches": "x" if i > 0 else None,
            }
            layout[y_key] = {
                "title": {"text": code, "font": {"size": 11, "color": "#787774"}},
                "domain": [bottom, top],
                "anchor": x_id,
            }
        return {"data": traces, "layout": layout}


class ForecastIndicatorArgs(BaseModel):
    indicator_codes: list[str] = Field(
        description=(
            "One or more World Bank indicator codes to forecast. Pass a list "
            "even for a single code: ['NY.GDP.MKTP.CD']. For multi-indicator "
            "forecasts pass them all at once: "
            "['NY.GDP.MKTP.KD.ZG', 'SP.POP.GROW']. Up to 4 codes."
        )
    )
    horizon: int = Field(
        default=3,
        description="How many years to project forward. Range: 1–10. Default 3.",
    )
    method: str = Field(
        default="auto",
        description=(
            "Statistical method. 'auto' (default — picks ETS or ARIMA based on "
            "series shape), 'ets' (damped Holt-Winters), 'holt' (undamped Holt), "
            "'arima' (ARIMA(1,1,1)), or 'linear' (OLS regression)."
        ),
    )
    history_years: int = Field(
        default=12,
        description="Number of recent historical years to fit on. Default 12.",
    )
    layout: str = Field(
        default="auto",
        description=(
            "How to lay out multi-indicator charts. 'combined' = one shared "
            "y-axis (use when scales are comparable, or when the user said "
            "'in one plot' / 'same plot' / 'together'); 'separate' = stacked "
            "vertical subplots, one per indicator (use when scales differ "
            "wildly, or when the user said 'separate plots' / 'different "
            "plots' / 'side by side'); 'auto' (default) = the tool picks "
            "based on scale disparity."
        ),
    )


class ForecastIndicatorTool(Tool[ForecastIndicatorArgs]):
    """Fit a real time-series model to a Morocco WB indicator and project forward.

    Returns a CSV file the agent can pass to `visualize_data`, plus a markdown
    summary table that distinguishes historical vs projected rows.
    """

    def __init__(self, database_path: str) -> None:
        self.database_path = database_path
        self.file_system = LocalFileSystem()

    @property
    def name(self) -> str:
        return "forecast_indicator"

    @property
    def description(self) -> str:
        return (
            "Project a Morocco World Bank indicator forward using a real "
            "statistical model (damped Holt, Holt, or OLS). Returns a CSV with "
            "both historical and projected rows, plus 95% CI bands. Use this "
            "tool whenever the user asks to forecast, project, or extrapolate "
            "an indicator into future years."
        )

    def get_args_schema(self) -> Type[ForecastIndicatorArgs]:
        return ForecastIndicatorArgs

    _PALETTE = ["#111111", "#9F2F2D", "#1F6C9F", "#346538", "#956400"]

    # Translucent ribbon fills paired 1:1 with _PALETTE
    _RIBBON_FILLS = [
        "rgba(17, 17, 17, 0.10)",
        "rgba(159, 47, 45, 0.10)",
        "rgba(31, 108, 159, 0.10)",
        "rgba(52, 101, 56, 0.10)",
        "rgba(149, 100, 0, 0.10)",
    ]

    @staticmethod
    def _resolve_layout(per_code: list[dict[str, Any]], requested: str) -> str:
        """Pick a layout when the agent (or user) asked 'auto'.

        Heuristic: stack subplots when the largest series' magnitude is >5×
        the smallest, or when one series straddles zero while another doesn't
        (e.g. GDP growth swinging negative vs population growth always positive)
        — both cases would produce an unreadable shared-axis chart.
        """
        if requested in ("combined", "separate"):
            return requested
        if len(per_code) <= 1:
            return "combined"

        magnitudes = []
        sign_signals = []
        for p in per_code:
            vals = p["combined"]["value"].astype(float)
            mag = float(vals.abs().max() or 0.0)
            magnitudes.append(mag)
            sign_signals.append(bool((vals < 0).any()))

        if not magnitudes or min(magnitudes) <= 0:
            # If anything is essentially zero on this scale, splitting is safer
            return "separate" if max(magnitudes) > 0 else "combined"

        scale_ratio = max(magnitudes) / min(magnitudes)
        sign_clash = any(sign_signals) and not all(sign_signals)
        if scale_ratio > 5.0 or sign_clash:
            return "separate"
        return "combined"

    @classmethod
    def _build_forecast_chart(
        cls,
        per_code: list[dict[str, Any]],
        requested: str,
        layout_mode: str = "combined",
    ) -> dict[str, Any]:
        """Plotly figure: one solid historical + one dashed projected + CI
        ribbon per indicator (each in its own colour). When `layout_mode` is
        'separate', traces are split across vertical subplots, one per code."""
        single = len(per_code) == 1
        if single:
            return cls._build_combined_chart(per_code, requested, force_single=True)
        if layout_mode == "separate":
            return cls._build_separate_chart(per_code, requested)
        return cls._build_combined_chart(per_code, requested, force_single=False)

    @classmethod
    def _build_combined_chart(
        cls,
        per_code: list[dict[str, Any]],
        requested: str,
        force_single: bool,
    ) -> dict[str, Any]:
        traces: list[dict[str, Any]] = []
        for i, p in enumerate(per_code):
            color = cls._PALETTE[i % len(cls._PALETTE)]
            ribbon_fill = cls._RIBBON_FILLS[i % len(cls._RIBBON_FILLS)]
            traces.extend(cls._traces_for_one(p, color, ribbon_fill, force_single=force_single))

        if force_single:
            p = per_code[0]
            title_text = f"{p['code']} — {cls._method_pretty(p['method'])}" + (
                " · auto" if requested == "auto" else ""
            )
            yaxis_title = p["code"]
        else:
            title_text = "Forecast — " + " · ".join(p["code"] for p in per_code)
            yaxis_title = "Value"

        layout: dict[str, Any] = {
            "title": {
                "text": title_text,
                "font": {"size": 14, "color": "#111111"},
                "x": 0.02,
                "xanchor": "left",
            },
            "xaxis": {
                "title": {"text": "Year", "font": {"size": 11, "color": "#787774"}},
                "type": "linear",
                "tickmode": "linear",
                "dtick": 1,
            },
            "yaxis": {
                "title": {"text": yaxis_title, "font": {"size": 11, "color": "#787774"}},
            },
            "showlegend": True,
            "legend": {"orientation": "h", "y": -0.22, "x": 0, "xanchor": "left"},
        }
        return {"data": traces, "layout": layout}

    @classmethod
    def _build_separate_chart(
        cls,
        per_code: list[dict[str, Any]],
        requested: str,
    ) -> dict[str, Any]:
        """Stacked vertical subplots — one row per indicator, shared x-axis."""
        n = len(per_code)
        # Plotly subplot domains (top to bottom)
        gap = 0.06
        height_each = (1.0 - gap * (n - 1)) / n
        domains: list[tuple[float, float]] = []
        for i in range(n):
            top = 1.0 - i * (height_each + gap)
            bottom = top - height_each
            domains.append((bottom, top))  # (y0, y1)

        traces: list[dict[str, Any]] = []
        layout: dict[str, Any] = {
            "title": {
                "text": "Forecast — " + " · ".join(p["code"] for p in per_code),
                "font": {"size": 14, "color": "#111111"},
                "x": 0.02,
                "xanchor": "left",
            },
            "showlegend": True,
            "legend": {"orientation": "h", "y": -0.18, "x": 0, "xanchor": "left"},
        }

        for i, p in enumerate(per_code):
            color = cls._PALETTE[i % len(cls._PALETTE)]
            ribbon_fill = cls._RIBBON_FILLS[i % len(cls._RIBBON_FILLS)]
            x_axis_id = "x" if i == 0 else f"x{i + 1}"
            y_axis_id = "y" if i == 0 else f"y{i + 1}"

            for tr in cls._traces_for_one(p, color, ribbon_fill, force_single=False):
                tr["xaxis"] = x_axis_id
                tr["yaxis"] = y_axis_id
                traces.append(tr)

            # Shared x: hide tick labels on every panel except the bottom
            x_key = "xaxis" if i == 0 else f"xaxis{i + 1}"
            y_key = "yaxis" if i == 0 else f"yaxis{i + 1}"
            is_last = i == n - 1
            layout[x_key] = {
                "title": (
                    {"text": "Year", "font": {"size": 11, "color": "#787774"}}
                    if is_last else None
                ),
                "anchor": y_axis_id,
                "type": "linear",
                "tickmode": "linear",
                "dtick": 1,
                "showticklabels": is_last,
                "matches": "x" if i > 0 else None,
            }
            layout[y_key] = {
                "title": {"text": p["code"], "font": {"size": 11, "color": "#787774"}},
                "domain": [domains[i][0], domains[i][1]],
                "anchor": x_axis_id,
            }

        return {"data": traces, "layout": layout}

    @classmethod
    def _traces_for_one(
        cls,
        p: dict[str, Any],
        color: str,
        ribbon_fill: str,
        force_single: bool,
    ) -> list[dict[str, Any]]:
        code = p["code"]
        hist = p["hist"]
        proj = p["proj"]

        # Bridge point so the projected line visually starts where history ends
        if not hist.empty and not proj.empty:
            bridge = hist.iloc[[-1]][["year", "value"]].copy()
            bridge["lower"] = bridge["value"]
            bridge["upper"] = bridge["value"]
            proj_full = pd.concat(
                [bridge.assign(kind="projected"),
                 proj[["year", "value", "kind", "lower", "upper"]]],
                ignore_index=True,
            )
        else:
            proj_full = proj

        traces: list[dict[str, Any]] = []
        ci_name = f"{code} — 95% CI" if not force_single else "95% CI"

        # CI ribbon (drawn first so lines sit on top)
        if not proj_full.empty and proj_full["lower"].notna().any():
            xs = proj_full["year"].astype(int).tolist()
            up = proj_full["upper"].astype(float).tolist()
            lo = proj_full["lower"].astype(float).tolist()
            traces.append({
                "type": "scatter",
                "x": xs + xs[::-1],
                "y": up + lo[::-1],
                "fill": "toself",
                "fillcolor": ribbon_fill,
                "line": {"color": "rgba(0,0,0,0)"},
                "hoverinfo": "skip",
                "name": ci_name,
                "legendgroup": code,
                "showlegend": True,
            })

        hist_name = "Historical" if force_single else f"{code} — historical"
        proj_name = "Projected" if force_single else f"{code} — projected"

        if not hist.empty:
            traces.append({
                "type": "scatter",
                "mode": "lines+markers",
                "x": hist["year"].astype(int).tolist(),
                "y": hist["value"].astype(float).tolist(),
                "name": hist_name,
                "line": {"color": color, "width": 2.25},
                "marker": {"color": color, "size": 6},
                "legendgroup": code,
                "hovertemplate": "%{x}: <b>%{y:,.2f}</b><extra>" + hist_name + "</extra>",
            })

        if not proj_full.empty:
            traces.append({
                "type": "scatter",
                "mode": "lines+markers",
                "x": proj_full["year"].astype(int).tolist(),
                "y": proj_full["value"].astype(float).tolist(),
                "name": proj_name,
                "line": {"color": color, "width": 2.25, "dash": "dash"},
                "marker": {"color": color, "size": 6, "symbol": "diamond"},
                "legendgroup": code,
                "hovertemplate": "%{x}: <b>%{y:,.2f}</b><extra>" + proj_name + "</extra>",
            })

        return traces

    @staticmethod
    def _method_pretty(method: str) -> str:
        return {
            "ets":    "Damped Holt-Winters (ETS)",
            "holt":   "Holt's linear trend",
            "linear": "OLS linear regression",
            "arima":  "ARIMA(1,1,1)",
        }.get(method, method)

    async def execute(
        self, context: ToolContext, args: ForecastIndicatorArgs
    ) -> ToolResult:
        try:
            codes = [c.strip() for c in args.indicator_codes if c.strip()][:4]
            if not codes:
                return ToolResult(
                    success=False,
                    result_for_llm="forecast_indicator needs at least one indicator code.",
                    ui_component=UiComponent(
                        rich_component=RichTextComponent(
                            content="No indicator code provided.", markdown=False
                        ),
                        simple_component=SimpleTextComponent(text="No indicator code"),
                    ),
                )

            horizon = max(1, min(int(args.horizon), 10))
            requested = args.method if args.method in (
                "auto", "ets", "holt", "linear", "arima"
            ) else "auto"

            per_code: list[dict[str, Any]] = []
            missing: list[str] = []

            for code in codes:
                conn = _read_only_connection(self.database_path)
                try:
                    hist = pd.read_sql_query(
                        """
                        SELECT o.year AS year, o.value AS value
                        FROM observations o
                        JOIN indicators i ON i.id = o.indicator_id
                        WHERE i.code = ?
                        ORDER BY o.year
                        """,
                        conn,
                        params=(code,),
                    )
                finally:
                    conn.close()

                if hist.empty:
                    missing.append(code)
                    continue

                cutoff = hist["year"].max() - max(args.history_years, 4) + 1
                hist_window = hist[hist["year"] >= cutoff].copy()
                combined, chosen = forecast_mod.project(
                    hist_window, horizon=horizon, method=requested
                )
                per_code.append({
                    "code": code,
                    "method": chosen,
                    "hist": combined[combined["kind"] == "historical"].copy(),
                    "proj": combined[combined["kind"] == "projected"].copy(),
                    "combined": combined,
                    "last_hist_year": int(hist_window["year"].max()),
                    "n_hist": len(hist_window),
                })

            if not per_code:
                return ToolResult(
                    success=False,
                    result_for_llm=f"No data for {missing}.",
                    ui_component=UiComponent(
                        rich_component=RichTextComponent(
                            content=f"No data for {missing}.", markdown=False
                        ),
                        simple_component=SimpleTextComponent(
                            text=f"No data for {missing}"
                        ),
                    ),
                    metadata={"error_type": "no_data"},
                )

            layout_mode = args.layout if args.layout in ("auto", "combined", "separate") else "auto"
            resolved_layout = self._resolve_layout(per_code, layout_mode)
            chart_dict = self._build_forecast_chart(
                per_code=per_code,
                requested=requested,
                layout_mode=resolved_layout,
            )
            summary = self._build_forecast_summary(
                per_code=per_code,
                requested=requested,
                horizon=horizon,
                missing=missing,
                layout_mode=resolved_layout,
                layout_requested=layout_mode,
            )
            single = len(per_code) == 1
            chart_title = (
                f"{per_code[0]['code']} — forecast"
                if single
                else f"Forecast — {' · '.join(p['code'] for p in per_code)}"
            )

            return ToolResult(
                success=True,
                result_for_llm=summary,
                ui_component=UiComponent(
                    rich_component=ChartComponent(
                        chart_type="plotly",
                        data=chart_dict,
                        title=chart_title,
                        config={
                            "codes": [p["code"] for p in per_code],
                            "methods": [p["method"] for p in per_code],
                            "horizon": horizon,
                        },
                    ),
                    simple_component=SimpleTextComponent(text=summary),
                ),
                metadata={
                    "indicator_codes": [p["code"] for p in per_code],
                    "methods": [p["method"] for p in per_code],
                    "method_requested": requested,
                    "horizon": horizon,
                    "missing_codes": missing,
                    "layout": resolved_layout,
                    "layout_requested": layout_mode,
                },
            )

        except Exception as exc:
            logger.exception("forecast_indicator failed")
            return ToolResult(
                success=False,
                result_for_llm=(
                    f"Forecast failed: {type(exc).__name__}: {exc}. "
                    f"Verify the indicator codes and try again."
                ),
                ui_component=UiComponent(
                    rich_component=RichTextComponent(
                        content=f"Forecast error: {exc}",
                        markdown=False,
                    ),
                    simple_component=SimpleTextComponent(
                        text=f"Forecast error: {exc}"
                    ),
                ),
                metadata={"error_type": "forecast_error"},
            )

    @staticmethod
    def _method_label(method: str) -> str:
        return {
            "ets":    "damped Holt-Winters (ETS)",
            "holt":   "Holt's linear trend",
            "linear": "OLS linear regression",
            "arima":  "ARIMA(1,1,1)",
        }.get(method, method)

    @classmethod
    def _build_forecast_summary(
        cls,
        per_code: list[dict[str, Any]],
        requested: str,
        horizon: int,
        missing: list[str],
        layout_mode: str = "combined",
        layout_requested: str = "auto",
    ) -> str:
        lines: list[str] = []
        single = len(per_code) == 1
        auto_note = " (auto-selected per series)" if requested == "auto" else ""

        if single:
            p = per_code[0]
            lines.append(f"**Forecast — {p['code']}**")
            lines.append(
                f"Model: **{cls._method_label(p['method'])}**{auto_note}. "
                f"Fitted on {p['n_hist']} historical years through "
                f"{p['last_hist_year']}; projecting {horizon} years."
            )
            lines.append("")
            lines.append("| Year | Value | Kind | 95% CI |")
            lines.append("|------|------:|------|--------|")
            for _, row in p["combined"].tail(horizon + 4).iterrows():
                ci = (
                    f"[{row['lower']:.2f}, {row['upper']:.2f}]"
                    if row["kind"] == "projected" and pd.notna(row["lower"])
                    else "—"
                )
                lines.append(
                    f"| {int(row['year'])} | {row['value']:.2f} | "
                    f"{row['kind']} | {ci} |"
                )
        else:
            codes = [p["code"] for p in per_code]
            lines.append(f"**Forecast — {', '.join(codes)}**")
            method_summary = " · ".join(
                f"{p['code']}: {cls._method_label(p['method'])}" for p in per_code
            )
            lines.append(f"Models{auto_note}: {method_summary}.")
            lines.append("")
            # Wide table: row per year, point + CI per indicator
            all_years = sorted({
                int(y)
                for p in per_code
                for y in p["combined"]["year"].tolist()
            })
            header_cells = ["Year"]
            sep_cells = ["------"]
            for code in codes:
                header_cells.append(f"{code} (value)")
                header_cells.append(f"{code} (95% CI)")
                sep_cells.append("------:")
                sep_cells.append("------")
            lines.append("| " + " | ".join(header_cells) + " |")
            lines.append("|" + "|".join(sep_cells) + "|")
            for y in all_years:
                cells = [str(y)]
                kind_marker = ""
                for p in per_code:
                    row = p["combined"][p["combined"]["year"] == y]
                    if row.empty:
                        cells.extend(["—", "—"])
                        continue
                    r = row.iloc[0]
                    cells.append(f"{r['value']:.2f}")
                    if r["kind"] == "projected" and pd.notna(r["lower"]):
                        cells.append(f"[{r['lower']:.2f}, {r['upper']:.2f}]")
                        kind_marker = "*"
                    else:
                        cells.append("—")
                # Add a small "*" suffix to projected rows for legibility
                cells[0] = cells[0] + ("*" if kind_marker else "")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
            lines.append("*projected*")

        if not (len(per_code) == 1):
            lines.append("")
            layout_word = "stacked subplots" if layout_mode == "separate" else "one shared chart"
            why = ""
            if layout_requested == "auto":
                why = " (auto-selected: scales were "
                why += "very different" if layout_mode == "separate" else "comparable"
                why += ")"
            lines.append(f"_Layout: {layout_word}{why}._")

        if missing:
            lines.append("")
            lines.append(f"_No data found for: {', '.join(missing)}._")

        lines.append("")
        lines.append(
            "_Do NOT call visualize_data — the forecast chart is already attached "
            "to this tool result._"
        )
        return "\n".join(lines)


# ── Simple always-authorized user resolver (thesis demo) ─────────────────────

class AlwaysAuthUserResolver(UserResolver):
    """Permits all requests as a fixed admin user (no auth for thesis demo)."""

    async def resolve_user(self, request_context: RequestContext) -> User:
        return User(
            id="guest",
            email="demo@morocco-economy.local",
            group_memberships=["admin", "user"],
        )


# ── Singleton agent ───────────────────────────────────────────────────────────

_agent: Agent | None = None


def create_agent() -> Agent:
    """
    Build and return the Morocco Vanna 2.0 Agent.

    Registered tools:
      - RunSqlTool (read-only SQLite, row-cap 10k, SELECT-only)
      - VisualizeDataTool (Plotly charts from DataFrame)
    """
    if not API_KEY:
        raise RuntimeError(
            f"Missing API key for LLM_PROVIDER={_PROVIDER!r}. "
            f"Set the corresponding env var (e.g. OPENROUTER_API_KEY, "
            f"OPENCODE_ZEN_API_KEY, OPENAI_API_KEY, or LLM_API_KEY for 'custom')."
        )
    logger.info("LLM provider=%s | model=%s | base=%s", _PROVIDER, SQL_MODEL, BASE_URL)
    llm = OpenAILlmService(
        model=SQL_MODEL,
        api_key=API_KEY,
        base_url=BASE_URL,
    )

    embed_fn = create_sentence_transformer_embedding_function(model_name=EMBED_MODEL)
    agent_memory = ChromaAgentMemory(
        persist_directory=str(CHROMA_PATH),
        collection_name="vanna_memory",
        embedding_function=embed_fn,
    )

    tools = ToolRegistry()
    sql_runner = SafeSqliteRunner(str(DB_PATH))
    tools.register_local_tool(
        RunSqlTool(sql_runner=sql_runner),
        access_groups=["admin", "user"],
    )
    tools.register_local_tool(
        VisualizeDataTool(),
        access_groups=["admin", "user"],
    )
    tools.register_local_tool(
        ForecastIndicatorTool(database_path=str(DB_PATH)),
        access_groups=["admin", "user"],
    )
    tools.register_local_tool(
        CompareIndicatorsTool(database_path=str(DB_PATH)),
        access_groups=["admin", "user"],
    )

    config = AgentConfig(
        stream_responses=True,
        temperature=0.0,
        max_tool_iterations=8,            # forecast mode chains run_sql → forecast → visualize
        include_thinking_indicators=False, # drops 1-2 LLM calls/question of "thinking" UI noise
        auto_save_conversations=False,     # skip the conversation-store round-trip per turn
    )

    system_prompt = DefaultSystemPromptBuilder(base_prompt=MOROCCO_BASE_PROMPT)

    return Agent(
        llm_service=llm,
        tool_registry=tools,
        user_resolver=AlwaysAuthUserResolver(),
        config=config,
        agent_memory=agent_memory,
        system_prompt_builder=system_prompt,
    )


def get_agent() -> Agent:
    """Lazy singleton."""
    global _agent
    if _agent is None:
        _agent = create_agent()
    return _agent


def _component_to_text(comp: Any) -> str:
    """Best-effort extraction of human-readable text from a UiComponent."""
    rich = getattr(comp, "rich_component", None) or comp
    simple = getattr(comp, "simple_component", None)

    # Common shapes Vanna 2.0 emits
    for obj in (simple, rich):
        if obj is None:
            continue
        for attr in ("text", "content", "message", "value", "markdown"):
            val = getattr(obj, attr, None)
            if isinstance(val, str) and val.strip():
                return val
    return ""


def _format_with_history(question: str, history: list[dict[str, str]] | None) -> str:
    """Prepend a compact transcript of the recent conversation so the agent can
    resolve follow-ups like 'and 2021?' or 'what about inflation instead?'."""
    if not history:
        return question
    # Keep last 6 turns (3 exchanges) — enough context, bounded cost.
    recent = history[-6:]
    lines: list[str] = ["[Recent conversation — for context only, do not re-answer]"]
    for m in recent:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        # Trim assistant answers so we don't blow the prompt budget.
        if role == "assistant" and len(content) > 600:
            content = content[:600].rstrip() + " […]"
        label = "User" if role == "user" else "Analyst"
        lines.append(f"{label}: {content}")
    lines.append("")
    lines.append(f"[Current question]")
    lines.append(question)
    return "\n".join(lines)


async def _send_message_async(
    question: str,
    history: list[dict[str, str]] | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """
    Drive Agent.send_message() and collect every streamed UiComponent.

    Cache lookup on (model, normalized_question) before invoking the LLM.
    Stores result (including cold latency) after a successful run.

    Returns:
        {
            "components": [list of UiComponent],
            "messages": [{"role":"assistant","content": text}, ...],
            "text": str (concatenated assistant text),
            "raw_components": [list of dicts for serialisation],
            "_from_cache": bool,
            "_latency_s": float (wall-clock of the agent call, cold or cached),
        }
    """
    from vanna.core.user import RequestContext

    # ── Cache check (only stand-alone, default-mode questions) ───────────────
    start_wall = _time.monotonic()
    cache_key_q = question if (not history and not mode) else None
    if cache_key_q is not None:
        cached = _qa_cache.get(SQL_MODEL, cache_key_q)
        if cached is not None:
            latency = _time.monotonic() - start_wall
            logger.info("CACHE HIT  model=%s  latency=%.3fs  q=%s", SQL_MODEL, latency, question[:60])
            cached["_latency_s"] = latency
            return cached

    # ── Cold call ─────────────────────────────────────────────────────────────
    agent = get_agent()
    ctx = RequestContext()  # default no-auth context for thesis demo

    framed_question = _apply_mode(_format_with_history(question, history), mode)

    components: list[Any] = []
    text_parts: list[str] = []

    async for comp in agent.send_message(ctx, framed_question):
        components.append(comp)
        snippet = _component_to_text(comp)
        if snippet:
            text_parts.append(snippet)

    full_text = "\n".join(text_parts).strip()
    cold_latency = _time.monotonic() - start_wall

    response: dict[str, Any] = {
        "components": components,
        "messages": [{"role": "assistant", "content": full_text}] if full_text else [],
        "text": full_text,
        "raw_components": [
            (c.model_dump() if hasattr(c, "model_dump") else str(c)) for c in components
        ],
        "_from_cache": False,
        "_latency_s": cold_latency,
    }

    # ── Cache store (only for stand-alone questions) ─────────────────────────
    if cache_key_q is not None:
        _qa_cache.set(SQL_MODEL, cache_key_q, response, latency_s=cold_latency)
        logger.info("CACHE STORE  model=%s  latency=%.3fs  q=%s", SQL_MODEL, cold_latency, question[:60])

    return response


def chat(question: str) -> dict[str, Any]:
    """
    Ask the Vanna 2.0 Agent a question.

    Synchronous wrapper around the async streaming send_message API.
    The agent uses its ReAct loop to call RunSqlTool / VisualizeDataTool as needed.
    """
    import asyncio
    return asyncio.run(_send_message_async(question))
