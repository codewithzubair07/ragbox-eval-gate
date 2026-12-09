"""CLI entry point (`ragbox-eval`) for ragbox-eval-gate."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from ragbox_eval.baseline import (
    BaselineComparison,
    compare_baseline,
    load_baseline,
    save_baseline,
)
from ragbox_eval.client import RagBoxApiError, RagBoxClient, is_local_url
from ragbox_eval.config import load_config
from ragbox_eval.corpus import load_corpus, load_questions
from ragbox_eval.latency import run_latency_benchmark
from ragbox_eval.leak import run_leak_tests
from ragbox_eval.metrics import evaluate_retrieval
from ragbox_eval.regress import DEFAULT_CORRUPT_DOC_ID, run_regression_demo
from ragbox_eval.report import write_reports


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragbox-eval",
        description="Retrieval-quality, leak, and latency gate for RAG in a Box.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Override RAGBOX_URL (default: http://localhost:8080).",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        default=False,
        help="Allow sending bearer tokens over plain http:// to non-local hosts.",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=Path("data/corpus"),
        help="Path to markdown corpus directory (default: data/corpus).",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path("data/questions.yaml"),
        help="Path to questions YAML file (default: data/questions.yaml).",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("baselines/baseline.json"),
        help="Path to baseline JSON file (default: baselines/baseline.json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for report.json and report.md (default: current directory).",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("seed", help="Upsert corpus documents via PUT /api/v1/documents/{id}.")

    run_p = sub.add_parser("run", help="Evaluate retrieval quality and compare against baseline.")
    run_p.add_argument("--top-k", type=int, default=5, help="Top-K chunks to request (default: 5).")
    run_p.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Allowed drop below baseline before failing (default: 0.05).",
    )

    ub_p = sub.add_parser(
        "update-baseline",
        help="Run retrieval evaluation and save current scores as baseline.",
    )
    ub_p.add_argument("--top-k", type=int, default=5, help="Top-K chunks to request (default: 5).")

    leak_p = sub.add_parser("leak", help="Run collection-restriction and permission leak checks.")
    leak_p.add_argument(
        "--yes",
        "-y",
        action="store_true",
        default=False,
        help="Confirm creating temporary tokens, users, and documents on the target server.",
    )
    leak_p.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Exit 1 if any leak check is skipped.",
    )

    lat_p = sub.add_parser("latency", help="Sample /api/v1/query and report p50/p95 latencies.")
    lat_p.add_argument("--sample", type=int, default=5, help="Number of questions to query (5).")
    lat_p.add_argument("--top-k", type=int, default=5, help="Top-K chunks to request (default: 5).")

    reg_p = sub.add_parser(
        "regress",
        help="Seed clean temp collections, corrupt one doc, and verify regression gate fails.",
    )
    reg_p.add_argument(
        "--corrupt-doc",
        default=DEFAULT_CORRUPT_DOC_ID,
        help=f"Document ID to corrupt during regression demo (default: {DEFAULT_CORRUPT_DOC_ID}).",
    )
    reg_p.add_argument("--top-k", type=int, default=5, help="Top-K chunks to request (default: 5).")
    reg_p.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="Allowed drop below clean reference before failing (default: 0.05).",
    )

    return parser


def _cmd_seed(client: RagBoxClient, corpus_dir: Path, source: str) -> int:
    docs = load_corpus(corpus_dir)
    counts: dict[str, int] = {"created": 0, "updated": 0, "unchanged": 0}
    for doc in docs:
        resp = client.upsert_document(
            doc_id=doc.doc_id,
            content=doc.content,
            collection=doc.collection,
            metadata=doc.metadata,
            source=source,
        )
        action = str(resp.get("action", "updated"))
        counts[action] = counts.get(action, 0) + 1
        print(
            f"seeded {doc.doc_id} (collection={doc.collection}, action={action}, "
            f"chunks={resp.get('chunks', '?')})"
        )
    print(f"Seeded {len(docs)} documents under source='{source}': {counts}")
    return 0


def _cmd_regress(
    client: RagBoxClient,
    corpus_dir: Path,
    questions_path: Path,
    output_dir: Path,
    corrupt_doc_id: str,
    top_k: int,
    tolerance: float,
) -> int:
    corpus = load_corpus(corpus_dir)
    questions = load_questions(questions_path)
    result = run_regression_demo(
        client=client,
        corpus=corpus,
        questions=questions,
        corrupt_doc_id=corrupt_doc_id,
        top_k=top_k,
        tolerance=tolerance,
    )
    payload = {
        "top_k": result.summary.top_k,
        "question_count": result.summary.question_count,
        "corrupt_doc_id": result.corrupt_doc_id,
        "reference_metrics": result.reference_summary.metrics_dict(),
        "metrics": result.summary.metrics_dict(),
        "baseline_comparison": result.comparison.to_dict(),
        "per_question": [r.to_dict() for r in result.summary.per_question],
        "cleanup_warnings": result.cleanup_warnings,
    }
    write_reports(
        output_dir=output_dir,
        target_url=client.base_url,
        section="regress",
        payload=payload,
    )
    for warning in result.cleanup_warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    m = result.summary.metrics_dict()
    ref_m = result.reference_summary.metrics_dict()
    print(
        f"Regress@{top_k} (corrupted={result.corrupt_doc_id}): "
        f"hit@k {ref_m['hit_at_k']:.4f}->{m['hit_at_k']:.4f}, "
        f"MRR {ref_m['mrr']:.4f}->{m['mrr']:.4f}, "
        f"nDCG@k {ref_m['ndcg_at_k']:.4f}->{m['ndcg_at_k']:.4f}"
    )
    dropped = [q.question_id for q in result.comparison.worsened_questions]
    if not result.comparison.passed:
        failing = [c.metric for c in result.comparison.checks if not c.passed]
        print(
            f"FAIL: regression detected on {failing}; dropped questions: {dropped}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: regression demo within tolerance ({tolerance}); dropped questions: {dropped}")
    return 0


def _cmd_run(
    client: RagBoxClient,
    questions_path: Path,
    baseline_path: Path,
    output_dir: Path,
    top_k: int,
    tolerance: float,
) -> int:
    questions = load_questions(questions_path)
    summary = evaluate_retrieval(client=client, questions=questions, top_k=top_k)

    comparison: BaselineComparison | None = None
    comparison_dict: dict[str, object] | None = None
    exit_code = 0
    error_note: str | None = None

    try:
        baseline = load_baseline(baseline_path)
        comparison = compare_baseline(
            summary=summary,
            baseline=baseline,
            tolerance=tolerance,
            baseline_path=str(baseline_path),
        )
        comparison_dict = comparison.to_dict()
        if not comparison.passed:
            exit_code = 1
    except FileNotFoundError as exc:
        error_note = str(exc)
        exit_code = 1

    payload = {
        "top_k": summary.top_k,
        "question_count": summary.question_count,
        "metrics": summary.metrics_dict(),
        "baseline_comparison": comparison_dict,
        "per_question": [r.to_dict() for r in summary.per_question],
    }
    if error_note is not None:
        payload["error"] = error_note

    write_reports(
        output_dir=output_dir,
        target_url=client.base_url,
        section="retrieval",
        payload=payload,
    )

    m = summary.metrics_dict()
    print(
        f"Retrieval@{top_k} ({summary.question_count} questions): "
        f"hit@k={m['hit_at_k']:.4f}, recall@k={m['recall_at_k']:.4f}, MRR={m['mrr']:.4f}"
    )
    if error_note is not None:
        print(f"FAIL: {error_note}", file=sys.stderr)
        return 1

    assert comparison is not None
    if exit_code == 0:
        print(f"PASS: all metrics within tolerance ({tolerance}) of {baseline_path}")
    else:
        failing = [c.metric for c in comparison.checks if not c.passed]
        print(f"FAIL: regression detected on {failing} (tolerance={tolerance})", file=sys.stderr)
    return exit_code


def _cmd_update_baseline(
    client: RagBoxClient,
    questions_path: Path,
    baseline_path: Path,
    top_k: int,
) -> int:
    ci_value = os.environ.get("CI", "").strip()
    if ci_value and ci_value.lower() not in {"0", "false"}:
        print(
            "Refusing to run `update-baseline` when CI environment variable is set.",
            file=sys.stderr,
        )
        return 1
    questions = load_questions(questions_path)
    summary = evaluate_retrieval(client=client, questions=questions, top_k=top_k)
    saved = save_baseline(baseline_path, summary)
    m = saved["metrics"]
    print(
        f"Updated baseline at {baseline_path}: "
        f"hit@k={m['hit_at_k']:.4f}, recall@k={m['recall_at_k']:.4f}, MRR={m['mrr']:.4f}"
    )
    return 0


def _cmd_leak(
    client: RagBoxClient,
    corpus_dir: Path,
    output_dir: Path,
    source: str,
    yes: bool = False,
    strict: bool = False,
) -> int:
    if not yes:
        target_kind = "loopback" if is_local_url(client.base_url) else "non-local"
        print(
            f"Refusing to run `leak` against {target_kind} target '{client.base_url}' without "
            "--yes: `leak` creates temporary tokens, users, and documents on the target server.",
            file=sys.stderr,
        )
        return 1

    corpus = load_corpus(corpus_dir)
    result = run_leak_tests(admin_client=client, corpus=corpus, source=source, strict=strict)
    write_reports(
        output_dir=output_dir,
        target_url=client.base_url,
        section="leak",
        payload=result.to_dict(),
    )
    for chk in result.checks:
        print(f"[{chk.status.upper()}] {chk.name}: {chk.detail}")
    for warning in result.cleanup_warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    if strict and any(c.status == "skipped" for c in result.checks):
        skipped_names = [c.name for c in result.checks if c.status == "skipped"]
        print(
            f"FAIL: --strict enabled and check(s) skipped: {skipped_names}",
            file=sys.stderr,
        )
    return 0 if result.passed else 1


def _cmd_latency(
    client: RagBoxClient,
    questions_path: Path,
    output_dir: Path,
    sample_size: int,
    top_k: int,
) -> int:
    questions = load_questions(questions_path)
    report = run_latency_benchmark(
        client=client,
        questions=questions,
        sample_size=sample_size,
        top_k=top_k,
    )
    write_reports(
        output_dir=output_dir,
        target_url=client.base_url,
        section="latency",
        payload=report.to_dict(),
    )
    print(
        f"Latency over {report.sample_count} /query calls "
        f"(total wall={report.total_wall_clock_ms:.1f}ms):"
    )
    for name, stats in (
        ("embeddingLatencyMs", report.embedding_latency_ms),
        ("searchLatencyMs", report.search_latency_ms),
        ("llmLatencyMs", report.llm_latency_ms),
        ("wallClockMs", report.wall_clock_ms),
    ):
        print(f"  {name}: p50={stats.p50_ms}ms, p95={stats.p95_ms}ms (n={stats.count})")
    return 0


def _cmd_regress(
    client: RagBoxClient,
    corpus_dir: Path,
    questions_path: Path,
    output_dir: Path,
    corrupt_doc_id: str,
    top_k: int,
    tolerance: float,
) -> int:
    corpus = load_corpus(corpus_dir)
    questions = load_questions(questions_path)
    result = run_regression_demo(
        client=client,
        corpus=corpus,
        questions=questions,
        corrupt_doc_id=corrupt_doc_id,
        top_k=top_k,
        tolerance=tolerance,
    )
    payload = {
        "top_k": result.summary.top_k,
        "question_count": result.summary.question_count,
        "corrupt_doc_id": result.corrupt_doc_id,
        "reference_metrics": result.reference_summary.metrics_dict(),
        "metrics": result.summary.metrics_dict(),
        "baseline_comparison": result.comparison.to_dict(),
        "per_question": [r.to_dict() for r in result.summary.per_question],
        "cleanup_warnings": result.cleanup_warnings,
    }
    write_reports(
        output_dir=output_dir,
        target_url=client.base_url,
        section="regress",
        payload=payload,
    )
    for warning in result.cleanup_warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    m = result.summary.metrics_dict()
    ref_m = result.reference_summary.metrics_dict()
    print(
        f"Regress@{top_k} (corrupted={result.corrupt_doc_id}): "
        f"hit@k {ref_m['hit_at_k']:.4f}->{m['hit_at_k']:.4f}, "
        f"MRR {ref_m['mrr']:.4f}->{m['mrr']:.4f}, "
        f"nDCG@k {ref_m['ndcg_at_k']:.4f}->{m['ndcg_at_k']:.4f}"
    )
    dropped = [q.question_id for q in result.comparison.worsened_questions]
    if not result.comparison.passed:
        failing = [c.metric for c in result.comparison.checks if not c.passed]
        print(
            f"FAIL: regression detected on {failing}; dropped questions: {dropped}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: regression demo within tolerance ({tolerance}); dropped questions: {dropped}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = load_config(base_url=args.url)
    try:
        client = RagBoxClient(
            base_url=config.base_url,
            token=config.token,
            timeout_s=config.timeout_s,
            insecure=args.insecure,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        if args.command == "seed":
            return _cmd_seed(client, args.corpus_dir, config.source)
        if args.command == "run":
            return _cmd_run(
                client,
                args.questions,
                args.baseline,
                args.output_dir,
                args.top_k,
                args.tolerance,
            )
        if args.command == "update-baseline":
            return _cmd_update_baseline(client, args.questions, args.baseline, args.top_k)
        if args.command == "leak":
            return _cmd_leak(
                client,
                args.corpus_dir,
                args.output_dir,
                config.source,
                yes=args.yes,
                strict=args.strict,
            )
        if args.command == "latency":
            return _cmd_latency(client, args.questions, args.output_dir, args.sample, args.top_k)
        if args.command == "regress":
            return _cmd_regress(
                client,
                args.corpus_dir,
                args.questions,
                args.output_dir,
                args.corrupt_doc,
                args.top_k,
                args.tolerance,
            )
        parser.error(f"Unknown command: {args.command}")
    except RagBoxApiError as exc:
        print(f"API error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
