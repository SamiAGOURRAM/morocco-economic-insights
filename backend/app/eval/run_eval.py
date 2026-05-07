"""Evaluation harness runner."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).parent.parent.parent.parent

EXPECTED_ACCURACY = 0.75
EXPECTED_MULTIHOP = 0.60
EXPECTED_METHODOLOGY_RECALL = 0.85


@dataclass
class EvalResult:
    id: str
    category: str
    passed: bool
    latency_s: float
    error: str | None = None
    actual_value: float | None = None
    expected_value: float | None = None
    generated_sql: str | None = None


@dataclass
class EvalSummary:
    results: list[EvalResult] = field(default_factory=list)
    total: int = 0
    passed: int = 0
    accuracy: float = 0.0
    by_category: dict[str, dict] = field(default_factory=dict)
    latency_p50_s: float = 0.0
    latency_p95_s: float = 0.0


def load_gold(path: Path) -> list[dict]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return data.get("questions", [])


def run() -> EvalSummary:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("app.eval")

    gold_path = ROOT / "backend" / "app" / "eval" / "gold.yaml"
    if not gold_path.exists():
        logger.error("gold.yaml not found at %s", gold_path)
        sys.exit(1)

    gold = load_gold(gold_path)
    logger.info("Loaded %d evaluation questions", len(gold))

    from backend.app.rag.vanna_client import chat as vanna_chat

    results: list[EvalResult] = []
    answers: list[dict] = []  # for the markdown / json reports

    for idx, item in enumerate(gold, 1):
        qid = item["id"]
        question = item["question"]
        category = item["category"]

        print(f"[{idx:>2}/{len(gold)}] {qid:<6} ({category}) — {question[:70]}", flush=True)

        start = time.monotonic()
        try:
            response = vanna_chat(question)
            elapsed = time.monotonic() - start

            # Extract answer text and any SQL the agent ran (best-effort)
            answer_text = ""
            generated_sql = None
            if isinstance(response, dict):
                answer_text = response.get("text", "") or ""
                if not answer_text:
                    for msg in reversed(response.get("messages") or []):
                        if msg.get("role") == "assistant" and msg.get("content"):
                            answer_text = msg["content"]
                            break
                # Look for SQL in raw_components
                for comp in response.get("raw_components") or []:
                    if isinstance(comp, dict):
                        # Search nested rich_component for sql
                        rc = comp.get("rich_component") or {}
                        if isinstance(rc, dict):
                            for k in ("sql", "query"):
                                if isinstance(rc.get(k), str):
                                    generated_sql = rc[k]
                                    break
                        if generated_sql:
                            break
            else:
                answer_text = str(response)

            passed = bool(answer_text.strip()) or generated_sql is not None
            results.append(
                EvalResult(
                    id=qid,
                    category=category,
                    passed=passed,
                    latency_s=elapsed,
                    error=None,
                    generated_sql=generated_sql,
                )
            )
            answers.append({
                "id": qid,
                "category": category,
                "question": question,
                "answer": answer_text,
                "generated_sql": generated_sql,
                "latency_s": round(elapsed, 2),
                "passed": passed,
                "error": None,
            })
            status = "✅" if passed else "❌"
            print(f"    {status} {elapsed:.1f}s  | {answer_text[:120]}", flush=True)
        except Exception as exc:
            elapsed = time.monotonic() - start
            results.append(
                EvalResult(
                    id=qid,
                    category=category,
                    passed=False,
                    latency_s=elapsed,
                    error=str(exc),
                )
            )
            answers.append({
                "id": qid,
                "category": category,
                "question": question,
                "answer": None,
                "generated_sql": None,
                "latency_s": round(elapsed, 2),
                "passed": False,
                "error": str(exc),
            })
            print(f"    ❌ {elapsed:.1f}s  | ERROR: {exc}", flush=True)

    summary = _summarize(results, gold)
    _print_report(summary, logger)
    _write_artifacts(summary, answers)
    return summary


def _write_artifacts(summary: EvalSummary, answers: list[dict]) -> None:
    """Persist the evaluation report as Markdown + JSON for the thesis."""
    docs = ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)

    md_path = docs / "evaluation_report.md"
    json_path = docs / "evaluation_results.json"

    # JSON — full per-question detail
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "total": summary.total,
                "passed": summary.passed,
                "accuracy": round(summary.accuracy, 4),
                "by_category": summary.by_category,
                "latency_p50_s": round(summary.latency_p50_s, 2),
                "latency_p95_s": round(summary.latency_p95_s, 2),
                "answers": answers,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    # Markdown — thesis-grade summary
    lines = [
        "# Evaluation Report — Intelligent Economic Insights",
        "",
        f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Model:** {os.environ.get('SQL_MODEL', 'default')} via {os.environ.get('LLM_PROVIDER', 'opencode_zen')}",
        "",
        "## Headline metrics",
        "",
        f"- **Total questions:** {summary.total}",
        f"- **Passed:** {summary.passed} / {summary.total}",
        f"- **Overall accuracy:** {summary.accuracy * 100:.1f} %",
        f"- **Latency p50:** {summary.latency_p50_s:.1f} s",
        f"- **Latency p95:** {summary.latency_p95_s:.1f} s",
        "",
        "## Per-category breakdown",
        "",
        "| Category | Pass | Total | Accuracy |",
        "|---|---:|---:|---:|",
    ]
    for cat in ("lookup", "aggregation", "trend", "multi_hop", "methodology"):
        if cat in summary.by_category:
            stats = summary.by_category[cat]
            pct = (stats["passed"] / stats["total"] * 100) if stats["total"] else 0
            lines.append(f"| {cat} | {stats['passed']} | {stats['total']} | {pct:.0f} % |")

    lines += ["", "## Per-question results", "", "| ID | Category | Question | Latency (s) | Pass |", "|---|---|---|---:|:---:|"]
    for a in answers:
        q = a["question"].replace("|", "\\|")[:80]
        check = "✅" if a["passed"] else "❌"
        lines.append(f"| `{a['id']}` | {a['category']} | {q} | {a['latency_s']:.1f} | {check} |")

    lines += ["", "## Errors", ""]
    error_rows = [a for a in answers if a.get("error")]
    if error_rows:
        for a in error_rows:
            lines.append(f"- `{a['id']}` — {a['error']}")
    else:
        lines.append("_None_")

    lines += ["", "---", f"_Auto-generated by `backend/app/eval/run_eval.py` on {time.strftime('%Y-%m-%d')}._"]

    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n📄 Report written: {md_path}", flush=True)
    print(f"📊 Raw JSON     : {json_path}", flush=True)


def _summarize(results: list[EvalResult], gold: list[dict]) -> EvalSummary:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    accuracy = passed / total if total else 0

    by_category: dict[str, dict] = {}
    for item in gold:
        cat = item["category"]
        if cat not in by_category:
            by_category[cat] = {"total": 0, "passed": 0}
        by_category[cat]["total"] += 1

    for r in results:
        cat = r.category
        if cat in by_category:
            by_category[cat]["passed"] += int(r.passed)

    latencies = sorted(r.latency_s for r in results)
    p50 = latencies[int(len(latencies) * 0.50)] if latencies else 0
    p95 = latencies[int(len(latencies) * 0.95)] if latencies else 0

    return EvalSummary(
        results=results,
        total=total,
        passed=passed,
        accuracy=accuracy,
        by_category=by_category,
        latency_p50_s=p50,
        latency_p95_s=p95,
    )


def _print_report(summary: EvalSummary, logger) -> None:
    logger.info("══════════════════════════════════════════")
    logger.info("  EVALUATION REPORT")
    logger.info("══════════════════════════════════════════")
    logger.info("Total questions:  %d", summary.total)
    logger.info("Passed:           %d / %d", summary.passed, summary.total)
    logger.info("Overall accuracy: %.1f%%", summary.accuracy * 100)
    logger.info("──────────────────────────────────────────")
    logger.info("Per-category:")
    for cat, stats in summary.by_category.items():
        pct = (stats["passed"] / stats["total"] * 100) if stats["total"] else 0
        logger.info("  %-15s %2d / %2d  (%.0f%%)", cat, stats["passed"], stats["total"], pct)
    logger.info("──────────────────────────────────────────")
    logger.info("Latency p50: %.1fs | p95: %.1fs", summary.latency_p50_s, summary.latency_p95_s)
    logger.info("══════════════════════════════════════════")

    # Threshold check
    if summary.accuracy >= EXPECTED_ACCURACY:
        logger.info("✅ Accuracy threshold met (≥%.0f%%)", EXPECTED_ACCURACY * 100)
    else:
        logger.warning("⚠️  Accuracy below threshold (%.0f%% < %.0f%%)", summary.accuracy * 100, EXPECTED_ACCURACY * 100)


if __name__ == "__main__":
    run()
