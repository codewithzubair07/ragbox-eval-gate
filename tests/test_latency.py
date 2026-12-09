"""Unit tests for latency sampling and percentile aggregation."""

from __future__ import annotations

import pytest
import responses

from ragbox_eval.client import RagBoxClient
from ragbox_eval.corpus import EvalQuestion
from ragbox_eval.latency import run_latency_benchmark


def _sample_questions() -> list[EvalQuestion]:
    return [
        EvalQuestion("q1", "eval-a", "Question 1?", ["eval-a--01"]),
        EvalQuestion("q2", "eval-b", "Question 2?", ["eval-b--01"]),
        EvalQuestion("q3", "eval-a", "Question 3?", ["eval-a--02"]),
    ]


def test_latency_benchmark_validates_inputs() -> None:
    client = RagBoxClient("https://ragbox.test", token="secret")
    with pytest.raises(ValueError, match="sample_size must be positive"):
        run_latency_benchmark(client, _sample_questions(), sample_size=0)
    with pytest.raises(ValueError, match="empty question list"):
        run_latency_benchmark(client, [], sample_size=5)


@responses.activate
def test_latency_benchmark_slices_sample_and_handles_missing_metrics() -> None:
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/query",
        json={
            "answer": "A1",
            "contexts": [],
            "metrics": {
                "embeddingLatencyMs": 10.0,
                "searchLatencyMs": 5,
                "llmLatencyMs": None,
                "chunksRetrieved": 4,
                "chunksUsed": 2,
            },
        },
        status=200,
    )
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/query",
        json={
            "answer": "A2",
            "contexts": [],
            "metrics": {
                "embeddingLatencyMs": 30.0,
                "searchLatencyMs": 15,
                "llmLatencyMs": True,
                "chunksRetrieved": False,
                "chunksUsed": 3,
            },
        },
        status=200,
    )

    client = RagBoxClient("https://ragbox.test", token="secret")
    report = run_latency_benchmark(client, _sample_questions(), sample_size=2, top_k=5)

    assert len(responses.calls) == 2
    assert report.sample_count == 2
    assert report.embedding_latency_ms.count == 2
    assert report.embedding_latency_ms.p50_ms == 20.0
    assert report.embedding_latency_ms.p95_ms == 29.0
    assert report.search_latency_ms.p50_ms == 10.0
    assert report.llm_latency_ms.count == 0
    assert report.llm_latency_ms.p50_ms is None
    assert report.samples[1].chunks_retrieved is None
    assert report.samples[1].chunks_used == 3
    payload = report.to_dict()
    assert payload["sample_count"] == 2
    assert len(payload["samples"]) == 2
