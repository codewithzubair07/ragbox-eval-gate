"""Retrieval-quality and latency percentile metrics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from ragbox_eval.client import RagBoxClient
from ragbox_eval.corpus import EvalQuestion


@dataclass(frozen=True)
class QuestionEvalResult:
    """Retrieval evaluation outcome for a single question."""

    question_id: str
    collection: str
    category: str
    question: str
    expected_doc_ids: list[str]
    retrieved_doc_ids: list[str]
    hit_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    rank: int | None
    score: float | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievalSummary:
    """Aggregated retrieval metrics across all questions."""

    top_k: int
    question_count: int
    hit_at_k: float
    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    per_question: list[QuestionEvalResult]

    def metrics_dict(self) -> dict[str, float]:
        return {
            "hit_at_k": round(self.hit_at_k, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "mrr": round(self.mrr, 6),
            "ndcg_at_k": round(self.ndcg_at_k, 6),
        }


def dedupe_doc_ids(results: list[dict[str, Any]]) -> list[str]:
    """Extract unique documentIds in first-seen rank order from chunk results."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in results:
        doc_id = item.get("documentId")
        if not isinstance(doc_id, str) or not doc_id:
            continue
        if doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def hit_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Return 1.0 if at least one expected document appears in top-k unique docs, else 0.0."""
    if k <= 0 or not expected_doc_ids:
        return 0.0
    expected = set(expected_doc_ids)
    return 1.0 if any(doc_id in expected for doc_id in retrieved_doc_ids[:k]) else 0.0


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Fraction of expected documents present in top-k unique docs."""
    if k <= 0 or not expected_doc_ids:
        return 0.0
    expected = set(expected_doc_ids)
    found = sum(1 for doc_id in retrieved_doc_ids[:k] if doc_id in expected)
    return found / len(expected)


def first_match_rank(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    k: int | None = None,
) -> int | None:
    """Return 1-based rank of the first expected document, or None if not found."""
    if not expected_doc_ids:
        return None
    expected = set(expected_doc_ids)
    window = retrieved_doc_ids if k is None else retrieved_doc_ids[:k]
    for rank, doc_id in enumerate(window, start=1):
        if doc_id in expected:
            return rank
    return None


def reciprocal_rank(
    retrieved_doc_ids: list[str],
    expected_doc_ids: list[str],
    k: int | None = None,
) -> float:
    """1 / rank of the first expected document (1-based), or 0.0 if none found."""
    rank = first_match_rank(retrieved_doc_ids, expected_doc_ids, k)
    return 1.0 / rank if rank is not None else 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Compute binary-relevance nDCG@k over unique ranked document IDs."""
    if k <= 0 or not expected_doc_ids:
        return 0.0
    expected = set(expected_doc_ids)
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in expected:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(k, len(expected))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def best_expected_score(
    results: list[dict[str, Any]],
    expected_doc_ids: list[str],
) -> float | None:
    """Return the highest retrieval score among chunks matching expected_doc_ids."""
    expected = set(expected_doc_ids)
    best: float | None = None
    for item in results:
        doc_id = item.get("documentId")
        raw_score = item.get("score")
        if (
            isinstance(doc_id, str)
            and doc_id in expected
            and isinstance(raw_score, (int, float))
            and not isinstance(raw_score, bool)
        ):
            val = float(raw_score)
            if best is None or val > best:
                best = val
    return round(best, 6) if best is not None else None


def evaluate_retrieval(
    client: RagBoxClient,
    questions: list[EvalQuestion],
    top_k: int = 5,
) -> RetrievalSummary:
    """Run /api/v1/search for each question and aggregate retrieval metrics."""
    if not questions:
        raise ValueError("Cannot evaluate an empty question list")

    per_question: list[QuestionEvalResult] = []
    for q in questions:
        payload = client.search(query=q.question, top_k=top_k, collection=q.collection)
        raw_results = payload.get("results", [])
        results = raw_results if isinstance(raw_results, list) else []
        ranked_docs = dedupe_doc_ids(results)
        q_hit = hit_at_k(ranked_docs, q.expected_doc_ids, top_k)
        q_recall = recall_at_k(ranked_docs, q.expected_doc_ids, top_k)
        q_rank = first_match_rank(ranked_docs, q.expected_doc_ids, top_k)
        q_rr = 1.0 / q_rank if q_rank is not None else 0.0
        q_ndcg = ndcg_at_k(ranked_docs, q.expected_doc_ids, top_k)
        q_score = best_expected_score(results, q.expected_doc_ids)
        per_question.append(
            QuestionEvalResult(
                question_id=q.question_id,
                collection=q.collection,
                category=q.category,
                question=q.question,
                expected_doc_ids=list(q.expected_doc_ids),
                retrieved_doc_ids=ranked_docs[:top_k],
                hit_at_k=q_hit,
                recall_at_k=q_recall,
                reciprocal_rank=q_rr,
                ndcg_at_k=q_ndcg,
                rank=q_rank,
                score=q_score,
                passed=q_hit > 0.0,
            )
        )

    n = len(per_question)
    return RetrievalSummary(
        top_k=top_k,
        question_count=n,
        hit_at_k=sum(r.hit_at_k for r in per_question) / n,
        recall_at_k=sum(r.recall_at_k for r in per_question) / n,
        mrr=sum(r.reciprocal_rank for r in per_question) / n,
        ndcg_at_k=sum(r.ndcg_at_k for r in per_question) / n,
        per_question=per_question,
    )


def percentile(values: list[float], p: float) -> float | None:
    """Compute the p-th percentile (0..100) using linear interpolation."""
    if not values:
        return None
    if p < 0 or p > 100:
        raise ValueError(f"Percentile must be between 0 and 100, got {p}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])
