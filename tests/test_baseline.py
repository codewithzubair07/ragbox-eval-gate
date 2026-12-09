"""Unit tests for baseline comparison, tolerance gating, and report generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import responses

from ragbox_eval.baseline import compare_baseline, load_baseline, save_baseline
from ragbox_eval.cli import main
from ragbox_eval.metrics import QuestionEvalResult, RetrievalSummary


def _make_summary(
    hit: float,
    recall: float,
    mrr: float,
    ndcg: float,
    *,
    rank: int | None = None,
    score: float | None = None,
) -> RetrievalSummary:
    effective_rank = rank if rank is not None else (1 if hit > 0 else None)
    effective_score = score if score is not None else (0.9 if hit > 0 else None)
    return RetrievalSummary(
        top_k=5,
        question_count=1,
        hit_at_k=hit,
        recall_at_k=recall,
        mrr=mrr,
        ndcg_at_k=ndcg,
        per_question=[
            QuestionEvalResult(
                question_id="q1",
                collection="eval-a",
                category="standard",
                question="Sample question?",
                expected_doc_ids=["eval-a--01-deploy-prod"],
                retrieved_doc_ids=["eval-a--01-deploy-prod"] if hit > 0 else [],
                hit_at_k=hit,
                recall_at_k=recall,
                reciprocal_rank=mrr,
                ndcg_at_k=ndcg,
                rank=effective_rank,
                score=effective_score,
                passed=hit > 0,
            )
        ],
    )


def test_save_and_compare_baseline_tolerance(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    save_baseline(baseline_path, _make_summary(0.90, 0.85, 0.80, 0.82, rank=1, score=0.88))
    loaded = load_baseline(baseline_path)

    # Exact boundary (0.85 - 0.05 = 0.80) must pass despite float representation.
    exact_edge = compare_baseline(
        _make_summary(0.85, 0.80, 0.75, 0.77, rank=2, score=0.79),
        loaded,
        tolerance=0.05,
    )
    assert exact_edge.passed is True

    # Dropping MRR by 0.06 (> tolerance 0.05) must fail.
    regressed = compare_baseline(
        _make_summary(0.90, 0.85, 0.74, 0.82, rank=2, score=0.81),
        loaded,
        tolerance=0.05,
    )
    assert regressed.passed is False
    failed_metrics = [c.metric for c in regressed.checks if not c.passed]
    assert failed_metrics == ["mrr"]


@responses.activate
def test_cli_run_gate_pass_and_fail_without_leaking_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_token = "rat_super_secret_do_not_log"
    monkeypatch.setenv("RAGBOX_URL", "http://ragbox.test")
    monkeypatch.setenv("RAGBOX_TOKEN", secret_token)

    q_file = tmp_path / "questions.yaml"
    q_file.write_text(
        """questions:
  - id: q1
    collection: eval-a
    question: "Canary duration?"
    expected_doc_ids: ["eval-a--01-deploy-prod"]
  - id: q2
    collection: eval-b
    question: "Domestic per diem?"
    expected_doc_ids: ["eval-b--01-travel-domestic"]
""",
        encoding="utf-8",
    )

    baseline_file = tmp_path / "baseline.json"
    save_baseline(baseline_file, _make_summary(1.0, 1.0, 1.0, 1.0, rank=1, score=0.9))

    # First run: both questions hit rank 1 -> PASS
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/search",
        json={"results": [{"documentId": "eval-a--01-deploy-prod", "chunkIndex": 0, "score": 0.9}]},
        status=200,
    )
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/search",
        json={
            "results": [{"documentId": "eval-b--01-travel-domestic", "chunkIndex": 0, "score": 0.9}]
        },
        status=200,
    )

    out_dir = tmp_path / "out"
    rc_pass = main(
        [
            "--questions",
            str(q_file),
            "--baseline",
            str(baseline_file),
            "--output-dir",
            str(out_dir),
            "run",
            "--tolerance",
            "0.05",
        ]
    )
    assert rc_pass == 0

    # Second run: q2 misses -> hit@k drops to 0.5 -> FAIL (exit 1)
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/search",
        json={"results": [{"documentId": "eval-a--01-deploy-prod", "chunkIndex": 0, "score": 0.9}]},
        status=200,
    )
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/search",
        json={"results": [{"documentId": "eval-b--99-wrong", "chunkIndex": 0, "score": 0.4}]},
        status=200,
    )

    rc_fail = main(
        [
            "--questions",
            str(q_file),
            "--baseline",
            str(baseline_file),
            "--output-dir",
            str(out_dir),
            "run",
            "--tolerance",
            "0.05",
        ]
    )
    assert rc_fail == 1

    report_json = (out_dir / "report.json").read_text(encoding="utf-8")
    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert secret_token not in report_json
    assert secret_token not in report_md

    parsed = json.loads(report_json)
    assert parsed["retrieval"]["baseline_comparison"]["passed"] is False
    assert "q2" in report_md
