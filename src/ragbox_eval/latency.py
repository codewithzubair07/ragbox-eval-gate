"""Latency sampling against POST /api/v1/query (reporting only, never a pass/fail gate)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

from ragbox_eval.client import RagBoxClient
from ragbox_eval.corpus import EvalQuestion
from ragbox_eval.metrics import percentile


@dataclass(frozen=True)
class LatencyStats:
    """Summary percentiles for a single latency series (milliseconds)."""

    count: int
    p50_ms: float | None
    p95_ms: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LatencySample:
    """Per-question latency measurement from POST /api/v1/query."""

    question_id: str
    collection: str
    wall_clock_ms: float
    embedding_latency_ms: float | None
    search_latency_ms: float | None
    llm_latency_ms: float | None
    chunks_retrieved: int | None
    chunks_used: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LatencyReport:
    """Aggregated latency percentiles across sampled questions."""

    sample_count: int
    total_wall_clock_ms: float
    embedding_latency_ms: LatencyStats
    search_latency_ms: LatencyStats
    llm_latency_ms: LatencyStats
    wall_clock_ms: LatencyStats
    samples: list[LatencySample]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "total_wall_clock_ms": round(self.total_wall_clock_ms, 2),
            "embedding_latency_ms": self.embedding_latency_ms.to_dict(),
            "search_latency_ms": self.search_latency_ms.to_dict(),
            "llm_latency_ms": self.llm_latency_ms.to_dict(),
            "wall_clock_ms": self.wall_clock_ms.to_dict(),
            "samples": [s.to_dict() for s in self.samples],
        }


def _summarize(values: list[float]) -> LatencyStats:
    p50 = percentile(values, 50.0)
    p95 = percentile(values, 95.0)
    return LatencyStats(
        count=len(values),
        p50_ms=round(p50, 2) if p50 is not None else None,
        p95_ms=round(p95, 2) if p95 is not None else None,
    )


def _as_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _as_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def run_latency_benchmark(
    client: RagBoxClient,
    questions: list[EvalQuestion],
    sample_size: int = 5,
    top_k: int = 5,
) -> LatencyReport:
    """Query a sample of questions via /api/v1/query and aggregate p50/p95 latencies."""
    if sample_size <= 0:
        raise ValueError(f"sample_size must be positive, got {sample_size}")
    if not questions:
        raise ValueError("Cannot benchmark latency on empty question list")

    selected = questions[: min(sample_size, len(questions))]
    samples: list[LatencySample] = []
    suite_start = time.perf_counter()

    for q in selected:
        t0 = time.perf_counter()
        resp = client.query(question=q.question, top_k=top_k, collection=q.collection)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        metrics = resp.get("metrics") or {}
        if not isinstance(metrics, dict):
            metrics = {}
        samples.append(
            LatencySample(
                question_id=q.question_id,
                collection=q.collection,
                wall_clock_ms=round(wall_ms, 2),
                embedding_latency_ms=_as_optional_float(metrics.get("embeddingLatencyMs")),
                search_latency_ms=_as_optional_float(metrics.get("searchLatencyMs")),
                llm_latency_ms=_as_optional_float(metrics.get("llmLatencyMs")),
                chunks_retrieved=_as_optional_int(metrics.get("chunksRetrieved")),
                chunks_used=_as_optional_int(metrics.get("chunksUsed")),
            )
        )

    total_wall_ms = (time.perf_counter() - suite_start) * 1000.0

    emb_vals = [s.embedding_latency_ms for s in samples if s.embedding_latency_ms is not None]
    search_vals = [s.search_latency_ms for s in samples if s.search_latency_ms is not None]
    llm_vals = [s.llm_latency_ms for s in samples if s.llm_latency_ms is not None]
    wall_vals = [s.wall_clock_ms for s in samples]

    return LatencyReport(
        sample_count=len(samples),
        total_wall_clock_ms=total_wall_ms,
        embedding_latency_ms=_summarize(emb_vals),
        search_latency_ms=_summarize(search_vals),
        llm_latency_ms=_summarize(llm_vals),
        wall_clock_ms=_summarize(wall_vals),
        samples=samples,
    )
