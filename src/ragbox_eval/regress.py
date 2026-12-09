"""Demo regression command using isolated temporary collections."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import requests

from ragbox_eval.baseline import BaselineComparison, compare_baseline, summary_to_baseline_dict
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


@dataclass(frozen=True)
class RegressDemoResult:
    """Result of running the temporary-collection regression demo."""

    reference_summary: RetrievalSummary
    summary: RetrievalSummary
    comparison: BaselineComparison
    corrupt_doc_id: str
    cleanup_warnings: list[str] = field(default_factory=list)


def run_regression_demo(
    client: RagBoxClient,
    corpus: list[CorpusDocument],
    questions: list[EvalQuestion],
    corrupt_doc_id: str = DEFAULT_CORRUPT_DOC_ID,
    top_k: int = 5,
    tolerance: float = 0.05,
) -> RegressDemoResult:
    """Seed clean corpus in temp collections as reference, corrupt one doc, and compare."""
    corrupt_doc = next((d for d in corpus if d.doc_id == corrupt_doc_id), None)
    if corrupt_doc is None:
        raise ValueError(f"Unknown document ID for --corrupt-doc: {corrupt_doc_id}")

    run_id = uuid.uuid4().hex[:8]
    temp_collections = {doc.collection: f"eval-regress-{run_id}-{doc.collection}" for doc in corpus}
    temp_doc_ids = {doc.doc_id: f"regress-{run_id}--{doc.doc_id}" for doc in corpus}
    temp_source = f"eval-regress-{run_id}"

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

    uploaded_ids: list[str] = []
    cleanup_warnings: list[str] = []
    try:
        for doc in corpus:
            temp_id = temp_doc_ids[doc.doc_id]
            temp_col = temp_collections[doc.collection]
            client.upsert_document(
                doc_id=temp_id,
                content=doc.content,
                collection=temp_col,
                metadata={**doc.metadata, "collection": temp_col, "regress_demo": "true"},
                source=temp_source,
            )
            uploaded_ids.append(temp_id)

        reference_summary = evaluate_retrieval(client=client, questions=temp_questions, top_k=top_k)
        ref_baseline = summary_to_baseline_dict(reference_summary)

        corrupt_temp_col = temp_collections[corrupt_doc.collection]
        client.upsert_document(
            doc_id=temp_doc_ids[corrupt_doc_id],
            content=UNRELATED_REGRESSION_TEXT,
            collection=corrupt_temp_col,
            metadata={
                **corrupt_doc.metadata,
                "collection": corrupt_temp_col,
                "regress_demo": "true",
            },
            source=temp_source,
        )

        summary = evaluate_retrieval(client=client, questions=temp_questions, top_k=top_k)
        comparison = compare_baseline(
            summary=summary,
            baseline=ref_baseline,
            tolerance=tolerance,
            baseline_path="(clean temp-collection reference)",
        )
    finally:
        for temp_id in uploaded_ids:
            try:
                client.delete_document(temp_id)
            except (RagBoxApiError, requests.RequestException) as exc:
                cleanup_warnings.append(f"Failed to delete temporary document '{temp_id}': {exc}")

    return RegressDemoResult(
        reference_summary=reference_summary,
        summary=summary,
        comparison=comparison,
        corrupt_doc_id=corrupt_doc_id,
        cleanup_warnings=cleanup_warnings,
    )
