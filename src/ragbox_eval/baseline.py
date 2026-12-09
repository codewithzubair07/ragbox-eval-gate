"""Baseline persistence and tolerance-based regression comparison."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ragbox_eval.metrics import RetrievalSummary

METRIC_KEYS = ("hit_at_k", "recall_at_k", "mrr", "ndcg_at_k")
FLOAT_EPSILON = 1e-12


@dataclass(frozen=True)
class BaselineCheck:
    """Comparison result for a single aggregate retrieval metric."""

    metric: str
    baseline: float
    current: float
    threshold: float
    delta: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuestionRegression:
    """Per-question comparison against a saved baseline entry."""

    question_id: str
    collection: str
    expected_doc_ids: list[str]
    top_3_doc_ids: list[str]
    baseline_hit: float | None
    current_hit: float
    baseline_rank: int | None
    current_rank: int | None
    baseline_score: float | None
    current_score: float | None
    rank_change: str
    worsened: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BaselineComparison:
    """Overall gate comparison against a saved baseline."""

    passed: bool
    tolerance: float
    baseline_path: str
    checks: list[BaselineCheck]
    per_question_comparisons: list[QuestionRegression]
    worsened_questions: list[QuestionRegression]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "tolerance": self.tolerance,
            "baseline_path": self.baseline_path,
            "checks": [c.to_dict() for c in self.checks],
            "per_question_comparisons": [q.to_dict() for q in self.per_question_comparisons],
            "worsened_questions": [q.to_dict() for q in self.worsened_questions],
        }


def summary_to_baseline_dict(summary: RetrievalSummary) -> dict[str, Any]:
    """Build baseline payload dictionary from a RetrievalSummary."""
    per_question: dict[str, dict[str, Any]] = {}
    for item in summary.per_question:
        per_question[item.question_id] = {
            "hit": item.hit_at_k,
            "rank": item.rank,
            "score": item.score,
            "ndcg_at_k": round(item.ndcg_at_k, 6),
        }

    return {
        "updated_at": datetime.now(UTC).isoformat(),
        "top_k": summary.top_k,
        "question_count": summary.question_count,
        "metrics": summary.metrics_dict(),
        "per_question": per_question,
    }


def save_baseline(path: Path, summary: RetrievalSummary) -> dict[str, Any]:
    """Write aggregate and per-question retrieval scores atomically to baseline JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = summary_to_baseline_dict(summary)
    content = json.dumps(payload, indent=2) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return payload


def load_baseline(path: Path) -> dict[str, Any]:
    """Load saved baseline JSON."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Baseline file not found at {path}. "
            "Run `ragbox-eval update-baseline` against a healthy server first."
        )
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("metrics"), dict):
        raise ValueError(f"Invalid baseline format in {path}: expected 'metrics' object")
    return data


def _as_optional_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _as_optional_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _format_rank_change(base_rank: int | None, curr_rank: int | None) -> str:
    if base_rank is not None and curr_rank is not None:
        diff = base_rank - curr_rank
        sign = "+" if diff > 0 else ""
        return f"{base_rank} -> {curr_rank} ({sign}{diff})"
    if base_rank is not None and curr_rank is None:
        return f"{base_rank} -> miss"
    if base_rank is None and curr_rank is not None:
        return f"miss -> {curr_rank}"
    return "miss -> miss"


def compare_per_question(
    summary: RetrievalSummary,
    baseline: dict[str, Any],
) -> list[QuestionRegression]:
    """Compare each question's hit, rank, and score against saved baseline."""
    raw_per_q = baseline.get("per_question", {})
    base_map: dict[str, Any] = raw_per_q if isinstance(raw_per_q, dict) else {}

    comparisons: list[QuestionRegression] = []
    for item in summary.per_question:
        raw_entry = base_map.get(item.question_id)
        entry: dict[str, Any] = raw_entry if isinstance(raw_entry, dict) else {}

        base_hit = _as_optional_float(entry.get("hit"))
        base_rank = _as_optional_int(entry.get("rank"))
        base_score = _as_optional_float(entry.get("score"))
        base_ndcg = _as_optional_float(entry.get("ndcg_at_k"))

        rank_change = _format_rank_change(base_rank, item.rank)
        worsened = False
        if entry:
            if base_hit is not None and item.hit_at_k < base_hit:
                worsened = True
            elif base_rank is not None and item.rank is not None and item.rank > base_rank:
                worsened = True
            elif base_ndcg is not None and (item.ndcg_at_k + FLOAT_EPSILON) < base_ndcg:
                worsened = True

        comparisons.append(
            QuestionRegression(
                question_id=item.question_id,
                collection=item.collection,
                expected_doc_ids=list(item.expected_doc_ids),
                top_3_doc_ids=list(item.retrieved_doc_ids[:3]),
                baseline_hit=base_hit,
                current_hit=item.hit_at_k,
                baseline_rank=base_rank,
                current_rank=item.rank,
                baseline_score=base_score,
                current_score=item.score,
                rank_change=rank_change,
                worsened=worsened,
            )
        )
    return comparisons


def compare_baseline(
    summary: RetrievalSummary,
    baseline: dict[str, Any],
    tolerance: float = 0.05,
    baseline_path: str = "baselines/baseline.json",
) -> BaselineComparison:
    """Fail if any metric drops below baseline - tolerance."""
    if tolerance < 0:
        raise ValueError(f"Tolerance must be non-negative, got {tolerance}")

    baseline_metrics: dict[str, Any] = baseline["metrics"]
    current_metrics = summary.metrics_dict()
    checks: list[BaselineCheck] = []
    all_passed = True

    for key in METRIC_KEYS:
        if key not in baseline_metrics:
            raise ValueError(f"Baseline is missing required metric '{key}'")
        base_val = float(baseline_metrics[key])
        curr_val = float(current_metrics[key])
        threshold = max(0.0, base_val - tolerance)
        passed = (curr_val + FLOAT_EPSILON) >= threshold
        if not passed:
            all_passed = False
        checks.append(
            BaselineCheck(
                metric=key,
                baseline=round(base_val, 6),
                current=round(curr_val, 6),
                threshold=round(threshold, 6),
                delta=round(curr_val - base_val, 6),
                passed=passed,
            )
        )

    per_q_comparisons = compare_per_question(summary, baseline)
    worsened = [q for q in per_q_comparisons if q.worsened]

    return BaselineComparison(
        passed=all_passed,
        tolerance=tolerance,
        baseline_path=baseline_path,
        checks=checks,
        per_question_comparisons=per_q_comparisons,
        worsened_questions=worsened,
    )
