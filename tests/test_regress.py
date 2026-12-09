"""Unit tests for the temporary-collection regression demo (`regress`)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import responses

from ragbox_eval.cli import main
from ragbox_eval.client import RagBoxClient
from ragbox_eval.corpus import CorpusDocument, EvalQuestion
from ragbox_eval.regress import UNRELATED_REGRESSION_TEXT, run_regression_demo


def _sample_corpus_and_questions() -> tuple[list[CorpusDocument], list[EvalQuestion]]:
    corpus = [
        CorpusDocument(
            doc_id="eval-a--01-deploy-prod",
            collection="eval-a",
            filename="01-deploy-prod.md",
            content="Canary deployment runs for 30 minutes with helm rollback.",
            metadata={"collection": "eval-a"},
        ),
        CorpusDocument(
            doc_id="eval-b--01-travel-domestic",
            collection="eval-b",
            filename="01-travel-domestic.md",
            content="Domestic meal per diem cap is $75 per day.",
            metadata={"collection": "eval-b"},
        ),
    ]
    questions = [
        EvalQuestion(
            question_id="q1",
            collection="eval-a",
            question="How long does canary deployment run?",
            expected_doc_ids=["eval-a--01-deploy-prod"],
        ),
        EvalQuestion(
            question_id="q2",
            collection="eval-b",
            question="What is the domestic meal per diem cap?",
            expected_doc_ids=["eval-b--01-travel-domestic"],
        ),
    ]
    return corpus, questions


def _mock_regress_server(
    *,
    clean_q1_hit: bool = True,
    clean_q2_hit: bool = True,
    fail_delete_doc: bool = False,
) -> dict[str, str]:
    stored_docs: dict[str, str] = {}

    def _upsert_cb(request: responses.PreparedRequest) -> tuple[int, dict[str, str], str]:
        doc_id = (request.url or "").rsplit("/", 1)[-1]
        body = json.loads(request.body)
        stored_docs[doc_id] = str(body["content"])
        return (200, {}, json.dumps({"documentId": doc_id, "chunks": 1, "action": "created"}))

    def _search_cb(request: responses.PreparedRequest) -> tuple[int, dict[str, str], str]:
        body = json.loads(request.body)
        col = str(body["collection"])
        matching = [doc_id for doc_id in stored_docs if f"-{col}" in col]
        # Find the doc belonging to this collection by matching suffix in temp doc_id.
        if col.endswith("eval-a"):
            target_id = next((k for k in stored_docs if k.endswith("--eval-a--01-deploy-prod")), "")
            content = stored_docs.get(target_id, "")
            if content == UNRELATED_REGRESSION_TEXT:
                return (200, {}, json.dumps({"results": [], "count": 0}))
            if clean_q1_hit and target_id:
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "results": [{"documentId": target_id, "chunkIndex": 0, "score": 0.92}],
                            "count": 1,
                        }
                    ),
                )
            return (200, {}, json.dumps({"results": [], "count": 0}))
        if col.endswith("eval-b"):
            target_id = next(
                (k for k in stored_docs if k.endswith("--eval-b--01-travel-domestic")), ""
            )
            if clean_q2_hit and target_id and target_id in stored_docs:
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "results": [{"documentId": target_id, "chunkIndex": 0, "score": 0.88}],
                            "count": 1,
                        }
                    ),
                )
        return (200, {}, json.dumps({"results": [], "count": len(matching)}))

    def _delete_cb(request: responses.PreparedRequest) -> tuple[int, dict[str, str], str]:
        doc_id = (request.url or "").rsplit("/", 1)[-1]
        if fail_delete_doc and doc_id.endswith("--eval-a--01-deploy-prod"):
            return (
                500,
                {},
                json.dumps({"error": "delete_error", "message": "failed to delete temp doc"}),
            )
        stored_docs.pop(doc_id, None)
        return (204, {}, "")

    responses.add_callback(
        responses.PUT,
        re.compile(r"https://ragbox\.test/api/v1/documents/regress-.*"),
        callback=_upsert_cb,
        content_type="application/json",
    )
    responses.add_callback(
        responses.POST,
        "https://ragbox.test/api/v1/search",
        callback=_search_cb,
        content_type="application/json",
    )
    responses.add_callback(
        responses.DELETE,
        re.compile(r"https://ragbox\.test/api/v1/documents/regress-.*"),
        callback=_delete_cb,
        content_type="application/json",
    )
    return stored_docs


def test_regress_rejects_unknown_corrupt_doc_id() -> None:
    corpus, questions = _sample_corpus_and_questions()
    client = RagBoxClient("https://ragbox.test", token="secret")
    with pytest.raises(ValueError, match="Unknown document ID"):
        run_regression_demo(client, corpus, questions, corrupt_doc_id="does-not-exist")


@responses.activate
def test_regress_uses_evaluated_clean_reference_and_cleans_up() -> None:
    corpus, questions = _sample_corpus_and_questions()
    stored_docs = _mock_regress_server(clean_q1_hit=True)

    client = RagBoxClient("https://ragbox.test", token="secret")
    result = run_regression_demo(
        client,
        corpus,
        questions,
        corrupt_doc_id="eval-a--01-deploy-prod",
        top_k=5,
        tolerance=0.05,
    )

    assert result.reference_summary.hit_at_k == 1.0
    assert result.summary.hit_at_k == 0.5
    assert result.comparison.passed is False
    assert [q.question_id for q in result.comparison.worsened_questions] == ["q1"]
    assert result.cleanup_warnings == []
    # All temporary documents must be deleted.
    assert stored_docs == {}

    # Verify clean seed (2) + clean eval (2) + corrupt upsert (1) + corrupt eval (2) + delete (2).
    put_calls = [c for c in responses.calls if c.request.method == "PUT"]
    assert len(put_calls) == 3
    # First 2 PUTs seed the clean corpus before any /search runs.
    search_indices = [i for i, c in enumerate(responses.calls) if c.request.method == "POST"]
    put_indices = [i for i, c in enumerate(responses.calls) if c.request.method == "PUT"]
    assert put_indices[0] < search_indices[0]
    assert put_indices[1] < search_indices[0]
    assert search_indices[1] < put_indices[2] < search_indices[2]


@responses.activate
def test_regress_compares_against_actual_clean_reference_not_synthetic_perfect() -> None:
    corpus, questions = _sample_corpus_and_questions()
    _mock_regress_server(clean_q1_hit=True, clean_q2_hit=False)

    client = RagBoxClient("https://ragbox.test", token="secret")
    result = run_regression_demo(
        client,
        corpus,
        questions,
        corrupt_doc_id="eval-a--01-deploy-prod",
        top_k=5,
        tolerance=0.05,
    )

    assert result.reference_summary.hit_at_k == 0.5
    assert result.summary.hit_at_k == 0.0
    assert result.comparison.passed is False
    assert [q.question_id for q in result.comparison.worsened_questions] == ["q1"]


@responses.activate
def test_cli_regress_exits_1_names_dropped_questions_and_reports_cleanup_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RAGBOX_URL", "https://ragbox.test")
    monkeypatch.setenv("RAGBOX_TOKEN", "regress-secret-token")

    _mock_regress_server(clean_q1_hit=True, fail_delete_doc=True)

    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "eval-a").mkdir(parents=True)
    (corpus_dir / "eval-b").mkdir(parents=True)
    (corpus_dir / "eval-a" / "01-deploy-prod.md").write_text(
        "Canary deployment runs for 30 minutes.", encoding="utf-8"
    )
    (corpus_dir / "eval-b" / "01-travel-domestic.md").write_text(
        "Domestic meal per diem cap is $75.", encoding="utf-8"
    )

    q_file = tmp_path / "questions.yaml"
    q_file.write_text(
        """questions:
  - id: q1
    collection: eval-a
    question: "How long does canary deployment run?"
    expected_doc_ids: ["eval-a--01-deploy-prod"]
  - id: q2
    collection: eval-b
    question: "What is the domestic meal per diem cap?"
    expected_doc_ids: ["eval-b--01-travel-domestic"]
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    rc = main(
        [
            "--corpus-dir",
            str(corpus_dir),
            "--questions",
            str(q_file),
            "--output-dir",
            str(out_dir),
            "regress",
            "--corrupt-doc",
            "eval-a--01-deploy-prod",
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "q1" in captured.err
    assert "WARNING:" in captured.err
    assert "eval-a--01-deploy-prod" in captured.err
    assert "regress-secret-token" not in captured.err

    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Regression Demo (`regress`)" in report_md
    assert "### Questions That Got Worse vs Baseline" in report_md
    assert "q1" in report_md
    assert "### Cleanup Warnings" in report_md
    assert "eval-a--01-deploy-prod" in report_md
