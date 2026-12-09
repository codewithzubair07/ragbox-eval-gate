"""Load the evaluation corpus and question dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CorpusDocument:
    """A single markdown document belonging to an evaluation collection."""

    doc_id: str
    collection: str
    filename: str
    content: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class EvalQuestion:
    """An evaluation question with ground-truth expected document IDs."""

    question_id: str
    collection: str
    question: str
    expected_doc_ids: list[str]
    category: str = "standard"


def load_corpus(corpus_dir: Path) -> list[CorpusDocument]:
    """Load markdown documents organized under <corpus_dir>/<collection>/*.md."""
    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    docs: list[CorpusDocument] = []
    for collection_dir in sorted(p for p in corpus_dir.iterdir() if p.is_dir()):
        collection = collection_dir.name
        for md_path in sorted(collection_dir.glob("*.md")):
            content = md_path.read_text(encoding="utf-8").strip()
            if not content:
                continue
            doc_id = f"{collection}--{md_path.stem}"
            docs.append(
                CorpusDocument(
                    doc_id=doc_id,
                    collection=collection,
                    filename=md_path.name,
                    content=content,
                    metadata={
                        "filename": md_path.name,
                        "collection": collection,
                        "suite": "ragbox-eval-gate",
                    },
                )
            )
    if not docs:
        raise ValueError(f"No markdown documents found in {corpus_dir}")
    return docs


def load_questions(questions_path: Path) -> list[EvalQuestion]:
    """Load evaluation questions from YAML."""
    if not questions_path.is_file():
        raise FileNotFoundError(f"Questions file not found: {questions_path}")

    raw: Any = yaml.safe_load(questions_path.read_text(encoding="utf-8"))
    items = raw.get("questions", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"No questions found in {questions_path}")

    questions: list[EvalQuestion] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"Question entry {idx} must be a mapping")
        expected = [str(x) for x in item.get("expected_doc_ids", [])]
        if not expected:
            raise ValueError(f"Question {item.get('id', idx)} has empty expected_doc_ids")
        questions.append(
            EvalQuestion(
                question_id=str(item["id"]),
                collection=str(item["collection"]),
                question=str(item["question"]),
                expected_doc_ids=expected,
                category=str(item.get("category", "standard")),
            )
        )
    return questions
