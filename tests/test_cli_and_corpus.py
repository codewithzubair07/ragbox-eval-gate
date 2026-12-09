"""Unit tests for corpus/questions integrity, seed, and latency commands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import responses

from ragbox_eval.cli import main
from ragbox_eval.corpus import load_corpus, load_questions


def test_repo_corpus_and_questions_are_consistent() -> None:
    docs = load_corpus(Path("data/corpus"))
    questions = load_questions(Path("data/questions.yaml"))

    assert 12 <= len(docs) <= 15
    assert len(questions) == 25

    doc_map = {d.doc_id: d.collection for d in docs}
    assert set(doc_map.values()) == {"eval-a", "eval-b"}

    for q in questions:
        for exp_id in q.expected_doc_ids:
            assert exp_id in doc_map, f"Missing expected doc {exp_id} for {q.question_id}"
            assert doc_map[exp_id] == q.collection


@responses.activate
def test_cli_seed_upserts_with_eval_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAGBOX_URL", "https://ragbox.test")
    monkeypatch.setenv("RAGBOX_TOKEN", "seed-token")

    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "eval-a").mkdir(parents=True)
    (corpus_dir / "eval-b").mkdir(parents=True)
    (corpus_dir / "eval-a" / "doc1.md").write_text("# Doc 1\nBody A", encoding="utf-8")
    (corpus_dir / "eval-b" / "doc2.md").write_text("# Doc 2\nBody B", encoding="utf-8")

    responses.add(
        responses.PUT,
        "https://ragbox.test/api/v1/documents/eval-a--doc1",
        json={"documentId": "eval-a--doc1", "chunks": 1, "action": "created"},
        status=201,
    )
    responses.add(
        responses.PUT,
        "https://ragbox.test/api/v1/documents/eval-b--doc2",
        json={"documentId": "eval-b--doc2", "chunks": 1, "action": "updated"},
        status=200,
    )

    rc = main(["--corpus-dir", str(corpus_dir), "seed"])
    assert rc == 0

    body_0 = json.loads(responses.calls[0].request.body)
    assert body_0["collection"] == "eval-a"
    assert body_0["source"] == "eval"
    assert body_0["metadata"]["filename"] == "doc1.md"


@responses.activate
def test_cli_latency_reports_p50_and_p95(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAGBOX_URL", "https://ragbox.test")
    monkeypatch.setenv("RAGBOX_TOKEN", "query-token")

    q_file = tmp_path / "questions.yaml"
    q_file.write_text(
        """questions:
  - id: q1
    collection: eval-a
    question: "Question 1?"
    expected_doc_ids: ["eval-a--doc1"]
  - id: q2
    collection: eval-b
    question: "Question 2?"
    expected_doc_ids: ["eval-b--doc2"]
""",
        encoding="utf-8",
    )

    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/query",
        json={
            "answer": "Ans 1",
            "contexts": [],
            "metrics": {
                "embeddingLatencyMs": 20,
                "searchLatencyMs": 10,
                "llmLatencyMs": 500,
                "chunksRetrieved": 3,
                "chunksUsed": 3,
            },
        },
        status=200,
    )
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/query",
        json={
            "answer": "Ans 2",
            "contexts": [],
            "metrics": {
                "embeddingLatencyMs": 40,
                "searchLatencyMs": 30,
                "llmLatencyMs": None,
                "chunksRetrieved": 2,
                "chunksUsed": 2,
            },
        },
        status=200,
    )

    out_dir = tmp_path / "out"
    rc = main(
        [
            "--questions",
            str(q_file),
            "--output-dir",
            str(out_dir),
            "latency",
            "--sample",
            "2",
        ]
    )
    assert rc == 0

    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    lat = report["latency"]
    assert lat["sample_count"] == 2
    assert lat["embedding_latency_ms"]["p50_ms"] == 30.0
    assert lat["search_latency_ms"]["p95_ms"] == 29.0
    assert lat["llm_latency_ms"]["count"] == 1
    assert lat["llm_latency_ms"]["p50_ms"] == 500.0
    assert "query-token" not in (out_dir / "report.md").read_text(encoding="utf-8")
