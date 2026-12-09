"""Render report.json and report.md without ever exposing secrets."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _load_existing_report(json_path: Path) -> dict[str, Any]:
    if not json_path.is_file():
        return {}
    try:
        data: Any = json.loads(json_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


def _fmt_num(value: Any, decimals: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:.{decimals}f}"
    return str(value)


def _render_retrieval_section(retrieval: dict[str, Any], heading: str) -> list[str]:
    scores = retrieval.get("metrics", {})
    lines: list[str] = [
        f"## {heading}",
        "",
        f"- Top-K: `{retrieval.get('top_k')}`",
        f"- Questions evaluated: `{retrieval.get('question_count')}`",
        "",
        "| Metric | Score |",
        "|---|---:|",
        f"| hit@k | {_fmt_num(scores.get('hit_at_k'))} |",
        f"| recall@k | {_fmt_num(scores.get('recall_at_k'))} |",
        f"| MRR | {_fmt_num(scores.get('mrr'))} |",
        f"| nDCG@k | {_fmt_num(scores.get('ndcg_at_k'))} |",
        "",
    ]

    comparison = retrieval.get("baseline_comparison")
    if isinstance(comparison, dict):
        status = "PASS" if comparison.get("passed") else "FAIL"
        lines.extend(
            [
                f"### Baseline Comparison ({status})",
                "",
                f"- Baseline file: `{comparison.get('baseline_path')}`",
                f"- Tolerance: `{comparison.get('tolerance')}`",
                "",
                "| Metric | Baseline | Current | Threshold | Delta | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for chk in comparison.get("checks", []):
            chk_status = "PASS" if chk.get("passed") else "FAIL"
            lines.append(
                f"| {chk.get('metric')} | {_fmt_num(chk.get('baseline'))} | "
                f"{_fmt_num(chk.get('current'))} | {_fmt_num(chk.get('threshold'))} | "
                f"{_fmt_num(chk.get('delta'))} | {chk_status} |"
            )
        lines.append("")

        worsened = comparison.get("worsened_questions", [])
        lines.append("### Questions That Got Worse vs Baseline")
        lines.append("")
        if not worsened:
            lines.append("No questions got worse compared to baseline.")
        else:
            lines.extend(
                [
                    "| ID | Collection | Expected IDs | Returned Top-3 IDs | Rank Change |",
                    "|---|---|---|---|---|",
                ]
            )
            for w in worsened:
                exp = ", ".join(w.get("expected_doc_ids", []))
                top3 = ", ".join(w.get("top_3_doc_ids", [])) or "(none)"
                lines.append(
                    f"| {w.get('question_id')} | {w.get('collection')} | "
                    f"`{exp}` | `{top3}` | {w.get('rank_change')} |"
                )
        lines.append("")

    failures = [
        q for q in retrieval.get("per_question", []) if isinstance(q, dict) and not q.get("passed")
    ]
    lines.append("### Failures by Question")
    lines.append("")
    if not failures:
        lines.append("No failed questions.")
    else:
        lines.extend(
            [
                "| ID | Collection | Category | Expected | Retrieved Top-3 |",
                "|---|---|---|---|---|",
            ]
        )
        for q in failures:
            exp = ", ".join(q.get("expected_doc_ids", []))
            ret = ", ".join(q.get("retrieved_doc_ids", [])[:3]) or "(none)"
            lines.append(
                f"| {q.get('question_id')} | {q.get('collection')} | "
                f"{q.get('category')} | `{exp}` | `{ret}` |"
            )
    lines.append("")
    return lines


def _render_cleanup_warnings(warnings: Any) -> list[str]:
    if not isinstance(warnings, list) or not warnings:
        return []
    lines = ["### Cleanup Warnings", ""]
    for warning in warnings:
        lines.append(f"- {warning}")
    lines.append("")
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    """Render report.md from the structured report dictionary."""
    lines: list[str] = [
        "# RAG in a Box Evaluation Report",
        "",
        f"- Generated at: `{report.get('generated_at', 'unknown')}`",
        f"- Target URL: `{report.get('target_url', 'unknown')}`",
        "",
    ]

    retrieval = report.get("retrieval")
    if isinstance(retrieval, dict):
        lines.extend(_render_retrieval_section(retrieval, "Retrieval Quality"))

    regress = report.get("regress")
    if isinstance(regress, dict):
        lines.extend(_render_retrieval_section(regress, "Regression Demo (`regress`)"))
        lines.extend(_render_cleanup_warnings(regress.get("cleanup_warnings")))

    leak = report.get("leak")
    if isinstance(leak, dict):
        leak_status = "PASS" if leak.get("passed") else "FAIL"
        lines.extend(
            [
                f"## Collection & Permission Leak Checks ({leak_status})",
                "",
                "| Check | Status | Detail |",
                "|---|---|---|",
            ]
        )
        checks = leak.get("checks", [])
        for chk in checks:
            detail = str(chk.get("detail", "")).replace("|", "\\|")
            lines.append(f"| {chk.get('name')} | {chk.get('status')} | {detail} |")
        lines.append("")

        skipped = [
            chk for chk in checks if isinstance(chk, dict) and chk.get("status") == "skipped"
        ]
        if skipped:
            strict_note = " (strict mode: failing gate)" if leak.get("strict") else ""
            lines.append(f"### Skipped Checks{strict_note}")
            lines.append("")
            for chk in skipped:
                lines.append(f"- **{chk.get('name')}**: {chk.get('detail')}")
            lines.append("")

        lines.extend(_render_cleanup_warnings(leak.get("cleanup_warnings")))

    latency = report.get("latency")
    if isinstance(latency, dict):
        lines.extend(
            [
                "## Latency Benchmark (Informational)",
                "",
                f"- Sampled questions: `{latency.get('sample_count')}`",
                f"- Total wall-clock time: `{_fmt_num(latency.get('total_wall_clock_ms'), 2)} ms`",
                "",
                "| Stage | Count | p50 (ms) | p95 (ms) |",
                "|---|---:|---:|---:|",
            ]
        )
        for label, key in (
            ("embeddingLatencyMs", "embedding_latency_ms"),
            ("searchLatencyMs", "search_latency_ms"),
            ("llmLatencyMs", "llm_latency_ms"),
            ("wallClockMs", "wall_clock_ms"),
        ):
            stat = latency.get(key, {})
            lines.append(
                f"| {label} | {stat.get('count', 0)} | "
                f"{_fmt_num(stat.get('p50_ms'), 2)} | {_fmt_num(stat.get('p95_ms'), 2)} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_reports(
    output_dir: Path,
    target_url: str,
    section: str,
    payload: dict[str, Any],
) -> tuple[Path, Path]:
    """Update a section in report.json and regenerate report.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    md_path = output_dir / "report.md"

    report = _load_existing_report(json_path)
    report["generated_at"] = datetime.now(UTC).isoformat()
    report["target_url"] = target_url
    report[section] = payload

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
