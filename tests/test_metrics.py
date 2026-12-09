"""Unit tests for retrieval metrics and /api/v1/search evaluation."""

from __future__ import annotations

import json

import pytest
import responses

from ragbox_eval.client import RagBoxClient
from ragbox_eval.corpus import EvalQuestion
from ragbox_eval.metrics import (
    dedupe_doc_ids,
    evaluate_retrieval,
    hit_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)


def test_dedupe_doc_ids_preserves_first_seen_rank() -> None:
    results = [
        {"documentId": "doc-a", "chunkIndex": 0, "score": 0.9},
        {"documentId": "doc-a", "chunkIndex": 1, "score": 0.85},
        {"documentId": "", "chunkIndex": 0, "score": 0.8},
        {"documentId": "doc-b", "chunkIndex": 2, "score": 0.75},
        {"documentId": "doc-a", "chunkIndex": 2, "score": 0.7},
    ]
    assert dedupe_doc_ids(results) == ["doc-a", "doc-b"]


def test_retrieval_metric_functions() -> None:
    retrieved = ["d1", "d2", "d3", "d4"]
    assert hit_at_k(retrieved, ["d3"], k=3) == 1.0
    assert hit_at_k(retrieved, ["d4"], k=3) == 0.0
    assert recall_at_k(retrieved, ["d2", "d5"], k=3) == 0.5
    assert recall_at_k(retrieved, ["d1", "d3"], k=3) == 1.0
    assert reciprocal_rank(retrieved, ["d3", "d4"], k=5) == pytest.approx(1.0 / 3.0)
    assert reciprocal_rank(retrieved, ["d9"], k=5) == 0.0


def test_percentile() -> None:
    assert percentile([], 50) is None
    assert percentile([42.0], 95) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == pytest.approx(38.5)


@responses.activate
def test_evaluate_retrieval_with_responses_mock() -> None:
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/search",
        json={
            "results": [
                {"documentId": "eval-a--01-deploy-prod", "chunkIndex": 0, "score": 0.91},
                {"documentId": "eval-a--01-deploy-prod", "chunkIndex": 1, "score": 0.88},
            ],
            "count": 2,
        },
        status=200,
    )
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/search",
        json={
            "results": [
                {"documentId": "eval-b--99-other", "chunkIndex": 0, "score": 0.70},
                {"documentId": "eval-b--01-travel-domestic", "chunkIndex": 0, "score": 0.65},
            ],
            "count": 2,
        },
        status=200,
    )

    client = RagBoxClient("https://ragbox.test", token="secret-token-value")
    questions = [
        EvalQuestion("q1", "eval-a", "How long is canary?", ["eval-a--01-deploy-prod"]),
        EvalQuestion("q2", "eval-b", "Domestic meal cap?", ["eval-b--01-travel-domestic"]),
    ]

    summary = evaluate_retrieval(client, questions, top_k=5)
    assert summary.question_count == 2
    assert summary.hit_at_k == 1.0
    assert summary.recall_at_k == 1.0
    assert summary.mrr == pytest.approx((1.0 + 0.5) / 2.0)

    first_req = json.loads(responses.calls[0].request.body)
    assert first_req == {"query": "How long is canary?", "topK": 5, "collection": "eval-a"}
    assert responses.calls[0].request.headers["Authorization"] == "Bearer secret-token-value"
