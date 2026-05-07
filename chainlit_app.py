"""
Chainlit application entrypoint for the Morocco Economic Insights chatbot.

Run:
    .venv\Scripts\python.exe -m chainlit run chainlit_app.py --port 8000
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import chainlit as cl
from dotenv import load_dotenv

# ── Load env defaults before importing anything that reads env vars ──────────
import os
os.environ.setdefault("LLM_PROVIDER", "opencode_zen")
os.environ.setdefault("SQL_MODEL", "minimax-m2.5-free")
os.environ.setdefault("SQLITE_PATH", "data/morocco.db")
os.environ.setdefault("CHROMA_PATH", "data/chroma_db")

_env = Path(__file__).resolve().parent / ".env.local"
if _env.exists():
    load_dotenv(_env)

from backend.app.rag.vanna_client import chat

logger = logging.getLogger("chainlit_app")

# ── Sample question action buttons ─────────────────────────────────────────

_SAMPLE_QUESTIONS = [
    ("GDP 2022", "What was Morocco's GDP in 2022?"),
    ("Unemployment Trend", "Show unemployment rate trend from 2015 to 2023"),
    ("Inflation 10y", "Average inflation in Morocco over the last 10 years"),
    ("GDP vs Pop Growth", "Compare GDP growth and population growth from 2015 to 2022"),
    ("Definition", "How is the unemployment rate defined?"),
]


@cl.action_callback("ask_sample")
async def on_ask_sample(action: cl.Action):
    """Handle a sample-question button click."""
    q = action.payload.get("question", "")
    if not q:
        return
    # Simulate the user asking
    await cl.Message(content=q, type="user_message").send()
    # Process it
    msg = cl.Message(content=q)  # dummy for on_message
    await on_message(msg)


@cl.set_starters
async def starters():
    return [
        cl.Starter(label=label, message=question)
        for label, question in _SAMPLE_QUESTIONS
    ]


# ── Chat lifecycle ──────────────────────────────────────────────────────────


@cl.on_chat_start
async def start() -> None:
    actions = [
        cl.Action(
            name="ask_sample",
            payload={"question": question},
            label=label,
            tooltip=question,
        )
        for label, question in _SAMPLE_QUESTIONS
    ]
    await cl.Message(
        content=(
            "##  Morocco Economic Insights\n\n"
            "Ask about **Moroccan economic indicators** from the World Bank.\n"
            "Click a button below or type your question."
        ),
        actions=actions,
    ).send()


@cl.on_message
async def on_message(message: cl.Message) -> None:
    question = message.content.strip()
    if not question:
        return

    # ── Call agent ──────────────────────────────────────────────────────────
    thinking = cl.Message(content="Searching...")
    await thinking.send()

    try:
        result = chat(question)
    except Exception as exc:
        thinking.content = f"Error: {type(exc).__name__}: {exc}"
        await thinking.update()
        return

    thinking.content = f"Done"
    await thinking.update()

    # ── Extract clean answer ────────────────────────────────────────────────
    answer_text = _extract_clean_answer(result)
    if answer_text:
        await cl.Message(content=answer_text).send()

    # ── Chart ───────────────────────────────────────────────────────────────
    fig = _extract_chart_from_raw(result)
    if fig:
        await cl.Plotly(name="chart", figure=fig, display="inline").send()

    # ── Dataframe ───────────────────────────────────────────────────────────
    df = _extract_dataframe_from_raw(result)
    if df is not None:
        await cl.Dataframe(name="data", df=df, display="inline").send()


# ── Clean answer extraction ─────────────────────────────────────────────────
# The agent emits multiple UiComponents — status bars, tool outputs, etc.
# We want ONLY the final natural-language answer (the LAST text-type component).


def _extract_clean_answer(result: dict) -> str:
    """
    Return the LAST natural-language text from the assistant.
    Filters out status updates, tool commands, raw CSV output, and chart metadata.
    Only keeps TEXT-type components that contain the actual analysis.
    """
    raw = result.get("raw_components", []) or []

    # Collect all TEXT components (not status_card, not dataframe, not chart)
    candidate_texts: list[str] = []
    for comp in raw:
        if not isinstance(comp, dict):
            continue
        rc = comp.get("rich_component") or {}
        if not isinstance(rc, dict):
            continue
        comp_type = str(rc.get("type", ""))

        # Only consider TEXT components
        if "text" not in comp_type.lower() and "TEXT" not in comp_type:
            continue

        sc = comp.get("simple_component") or {}
        text = sc.get("text", "") if isinstance(sc, dict) else ""
        text = text.strip()
        if not text:
            continue

        # Skip known noise
        lower = text.lower()
        skip_phrases = [
            "processing your request",
            "tool completed successfully",
            "tool failed",
            "executing tools",
            "response complete",
            "debug session ended",
            "results saved to file",
            "important: for visualize_data",
            "created visualization from",
            "year,value",  # raw CSV output
        ]
        if any(p in lower for p in skip_phrases):
            continue

        # Skip if the text is just CSV data (comma-separated numbers/lines)
        if re.match(r'^[\d\.,\s\n\r\-]+$', text):
            continue
        if text.count(",") > text.count(" ") and len(text) < 500:
            continue

        candidate_texts.append(text)

    if candidate_texts:
        return candidate_texts[-1].strip()

    return ""


# ── Chart extraction from serialized components ─────────────────────────────


def _extract_chart_from_raw(result: dict):
    """
    Find the first CHART component in raw_components and build a Plotly figure
    from its trace data.

    Vanna's VisualizeDataTool emits a UiComponent with:
      rich_component.type = 'chart'
      rich_component.data.data = [list of Plotly trace dicts]
    """
    try:
        from plotly import graph_objects as go
    except ImportError:
        return None

    raw = result.get("raw_components", []) or []
    for comp in raw:
        if not isinstance(comp, dict):
            continue
        rc = comp.get("rich_component") or {}
        if not isinstance(rc, dict):
            continue
        comp_type = str(rc.get("type", ""))
        if "chart" not in comp_type.lower():
            continue

        data = rc.get("data") or {}
        if not isinstance(data, dict):
            continue
        traces = data.get("data", [])
        if not traces:
            continue

        # Build figure from trace dicts
        fig = go.Figure()
        for trace in traces:
            if not isinstance(trace, dict):
                continue
            trace_type = trace.get("type", "scatter")
            if trace_type == "bar":
                fig.add_trace(go.Bar(trace))
            elif trace_type == "scatter":
                fig.add_trace(go.Scatter(trace))
            else:
                fig.add_trace(go.Scatter(trace))

        # Apply layout if present
        layout = data.get("layout") or {}
        if layout and isinstance(layout, dict):
            fig.update_layout(layout)

        fig.update_layout(
            template="plotly_white",
            margin=dict(l=40, r=20, t=40, b=40),
            hovermode="x unified",
        )
        return fig

    return None


# ── Dataframe extraction ────────────────────────────────────────────────────


def _extract_dataframe_from_raw(result: dict):
    """
    Extract a pandas DataFrame from serialized components, or parse
    the final answer's markdown table.
    """
    try:
        import pandas as pd
    except ImportError:
        return None

    raw = result.get("raw_components", []) or []

    # 1) Try explicit DATAFRAME component
    for comp in raw:
        if not isinstance(comp, dict):
            continue
        rc = comp.get("rich_component") or {}
        if not isinstance(rc, dict):
            continue
        comp_type = str(rc.get("type", ""))
        if "dataframe" not in comp_type.lower():
            continue
        # Dataframe data is often in the simple_component as CSV text
        sc = comp.get("simple_component") or {}
        text = sc.get("text", "")
        if text and "year" in text.lower() and "," in text:
            import io
            try:
                return pd.read_csv(io.StringIO(text.strip()))
            except Exception:
                pass

    # 2) Fallback: parse markdown table from the final answer
    answer = _extract_clean_answer(result)
    df = _parse_markdown_table(answer)
    return df


def _parse_markdown_table(text: str):
    """Try to extract a markdown table from text and return a DataFrame."""
    try:
        import pandas as pd
    except ImportError:
        return None
    if not text:
        return None
    # Match a markdown table: header row, separator row, data rows
    pattern = r'\|(.+)\|\s*\n\|[\-:|\s]+\|\s*\n((?:\|.+\|\s*\n?)+)'
    m = re.search(pattern, text)
    if not m:
        return None
    header = m.group(1)
    body = m.group(2)
    cols = [c.strip() for c in header.split("|")]
    rows = []
    for line in body.strip().split("\n"):
        line = line.strip()
        if line.startswith("|"):
            vals = [c.strip() for c in line.strip("|").split("|")]
            rows.append(vals)

    if not rows or not cols:
        return None
    # Ensure row length matches
    rows = [r for r in rows if len(r) == len(cols)]
    if not rows:
        return None
    try:
        return pd.DataFrame(rows, columns=cols)
    except Exception:
        return None
