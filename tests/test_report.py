"""Unit tests for report.json / report.md rendering and persistence."""

from __future__ import annotations

import json
from pathlib import Path

from ragbox_eval.report import render_markdown, write_reports


def test_render_markdown_includes_all_sections_failures_skipped_and_warnings() -> None:
    report = {
        "generated_at": "2026-12-10T00:00:00+00:00",
        "target_url": "https://ragbox.test",
        "retrieval": {
            "top_k": 5,
            "question_count": 2,
            "metrics": {"hit_at_k": 0.5, "recall_at_k": 0.5, "mrr": 0.5, "ndcg_at_k": 0.5},
            "baseline_comparison": {
                "passed": False,
                "baseline_path": "baselines/baseline.json",
                "tolerance": 0.05,
                "checks": [
                    {
                        "metric": "hit_at_k",
                        "baseline": 1.0,
                        "current": 0.5,
                        "threshold": 0.95,
                        "delta": -0.5,
                        "passed": False,
                    }
                ],
                "worsened_questions": [
                    {
                        "question_id": "q2",
                        "collection": "eval-b",
                        "expected_doc_ids": ["eval-b--01"],
                        "top_3_doc_ids": ["eval-b--99"],
                        "rank_change": "1 -> miss",
                    }
                ],
            },
            "per_question": [
                {
                    "question_id": "q1",
                    "collection": "eval-a",
                    "category": "standard",
                    "expected_doc_ids": ["eval-a--01"],
                    "retrieved_doc_ids": ["eval-a--01"],
                    "passed": True,
                },
                {
                    "question_id": "q2",
                    "collection": "eval-b",
                    "category": "paraphrase",
                    "expected_doc_ids": ["eval-b--01"],
                    "retrieved_doc_ids": ["eval-b--99"],
                    "passed": False,
                },
            ],
        },
        "leak": {
            "passed": False,
            "strict": True,
            "checks": [
                {"name": "token_a_search_isolation", "status": "inconclusive", "detail": "no hit"},
                {
                    "name": "permission_mode_readable_by",
                    "status": "skipped",
                    "detail": "AUTH_MODE=open",
                },
            ],
            "cleanup_warnings": ["Failed to revoke temporary token 'tok-a-id': HTTP 500"],
        },
        "latency": {
            "sample_count": 2,
            "total_wall_clock_ms": 123.45,
            "embedding_latency_ms": {"count": 2, "p50_ms": 15.0, "p95_ms": 20.0},
            "search_latency_ms": {"count": 2, "p50_ms": 10.0, "p95_ms": 12.0},
            "llm_latency_ms": {"count": 0, "p50_ms": None, "p95_ms": None},
            "wall_clock_ms": {"count": 2, "p50_ms": 50.0, "p95_ms": 60.0},
        },
    }

    md = render_markdown(report)
    assert "## Retrieval Quality" in md
    assert "### Baseline Comparison (FAIL)" in md
    assert "### Questions That Got Worse vs Baseline" in md
    assert "1 -> miss" in md
    assert "### Failures by Question" in md
    assert "q2" in md
    assert "## Collection & Permission Leak Checks (FAIL)" in md
    assert "### Skipped Checks (strict mode: failing gate)" in md
    assert "AUTH_MODE=open" in md
    assert "### Cleanup Warnings" in md
    assert "tok-a-id" in md
    assert "## Latency Benchmark (Informational)" in md
    assert "n/a" in md


def test_write_reports_merges_sections_and_recovers_from_corrupt_json(tmp_path: Path) -> None:
    json_path = tmp_path / "report.json"
    json_path.write_text("{not valid json", encoding="utf-8")

    _, md_path = write_reports(
        output_dir=tmp_path,
        target_url="https://ragbox.test",
        section="leak",
        payload={"passed": True, "checks": [{"name": "c1", "status": "passed", "detail": "ok"}]},
    )
    write_reports(
        output_dir=tmp_path,
        target_url="https://ragbox.test",
        section="latency",
        payload={"sample_count": 1, "total_wall_clock_ms": 10.0},
    )

    stored = json.loads(json_path.read_text(encoding="utf-8"))
    assert "leak" in stored
    assert "latency" in stored
    md_text = md_path.read_text(encoding="utf-8")
    assert "## Collection & Permission Leak Checks (PASS)" in md_text
    assert "## Latency Benchmark (Informational)" in md_text
