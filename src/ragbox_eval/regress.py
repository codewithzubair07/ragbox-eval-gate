"""Demo regression command using isolated temporary collections."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from ragbox_eval.baseline import BaselineComparison, compare_baseline, load_baseline
from ragbox_eval.client import RagBoxApiError, RagBoxClient
from ragbox_eval.corpus import CorpusDocument, EvalQuestion
from ragbox_eval.metrics import RetrievalSummary, evaluate_retrieval

DEFAULT_CORRUPT_DOC_ID = "eval-a--01-deploy-prod"

UNRELATED_REGRESSION_TEXT = (
    "# Deep-Sea Bioluminescent Jellyfish Taxonomy\n\n"
    "Atolla wyvillei inhabits the mesopelagic ocean below 1,000 meters and emits "
    "rhythmic blue bioluminescent flashes to startle predators in dark pelagic waters. "
    "Specimens display radially symmetric coronal grooves and twenty-two marginal tentacles."
)


def _in_memory_reference_baseline(
    questions: list[EvalQuestion],
    baseline_path: Path | None,
) -> tuple[dict[str, Any], str]:
    if baseline_path is not None and baseline_path.is_file():
        return load_baseline(baseline_path), str(baseline_path)

    per_q = {
        q.question_id: {"hit": 1.0, "rank": 1, "score": 1.0, "ndcg_at_k": 1.0}
        for q in questions
    }
    synthetic: dict[str, Any] = {
        "metrics": {
            "hit_at_k": 1.0,
            "recall_at_k": 1.0,
            "mrr": 1.0,
            "ndcg_at_k": 1.0,
        },
        "per_question": per_q,
    }
    return synthetic, "(in-memory demo reference)"


def run_regression_demo(
    client: RagBoxClient,
    corpus: list[CorpusDocument],
    questions: list[EvalQuestion],
    baseline_path: Path | None = None,
    corrupt_doc_id: str = DEFAULT_CORRUPT_DOC_ID,
    top_k: int = 5,
    tolerance: float = 0.05,
) -> tuple[RetrievalSummary, BaselineComparison, str]:
    """Seed corpus into a temp collection with one corrupted doc and evaluate the gate."""
    doc_ids = {d.doc_id for d in corpus}
    if corrupt_doc_id not in doc_ids:
        raise ValueError(f"Unknown document ID for --corrupt-doc: {corrupt_doc_id}")

    run_id = uuid.uuid4().hex[:8]
    temp_collections = {
        doc.collection: f"eval-regress-{run_id}-{doc.collection}" for doc in corpus
    }
    temp_doc_ids = {doc.doc_id: f"regress-{run_id}--{doc.doc_id}" for doc in corpus}

    uploaded_ids: list[str] = []
    try:
        for doc in corpus:
            temp_id = temp_doc_ids[doc.doc_id]
            temp_col = temp_collections[doc.collection]
            content = (
                UNRELATED_REGRESSION_TEXT if doc.doc_id == corrupt_doc_id else doc.content
            )
            client.upsert_document(
                doc_id=temp_id,
                content=content,
                collection=temp_col,
                metadata={**doc.metadata, "collection": temp_col, "regress_demo": "true"},
                source=f"eval-regress-{run_id}",
            )
            uploaded_ids.append(temp_id)

        temp_questions = [
            EvalQuestion(
                question_id=q.question_id,
                collection=temp_collections[q.collection],
                question=q.question,
                expected_doc_ids=[temp_doc_ids[eid] for eid in q.expected_doc_ids],
                category=q.category,
            )
            for q in questions
        ]
        summary = evaluate_retrieval(client=client, questions=temp_questions, top_k=top_k)
        ref_baseline, ref_label = _in_memory_reference_baseline(questions, baseline_path)
        comparison = compare_baseline(
            summary=summary,
            baseline=ref_baseline,
            tolerance=tolerance,
            baseline_path=ref_label,
        )
        return summary, comparison, corrupt_doc_id
    finally:
        for temp_id in uploaded_ids:
            try:
                client.delete_document(temp_id)
            except RagBoxApiError:
                pass
