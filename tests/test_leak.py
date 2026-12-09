"""Unit tests for collection-restriction and permission-mode leak tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import responses

from ragbox_eval.cli import main
from ragbox_eval.client import RagBoxClient
from ragbox_eval.corpus import CorpusDocument
from ragbox_eval.leak import run_leak_tests


def _sample_corpus() -> list[CorpusDocument]:
    return [
        CorpusDocument(
            doc_id="eval-a--01-deploy-prod",
            collection="eval-a",
            filename="01-deploy-prod.md",
            content="helm rollback ragbox",
            metadata={"collection": "eval-a"},
        ),
        CorpusDocument(
            doc_id="eval-b--02-travel-international",
            collection="eval-b",
            filename="02-travel-international.md",
            content="OANDA daily mid-market FX rate",
            metadata={"collection": "eval-b"},
        ),
    ]


def _mock_token_creation() -> None:
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/tokens",
        json={
            "id": "tok-a-id",
            "name": "eval-leak-a",
            "token": "rat_token_a_secret",
            "scopes": ["query"],
            "collections": ["eval-a"],
        },
        status=201,
    )
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/tokens",
        json={
            "id": "tok-b-id",
            "name": "eval-leak-b",
            "token": "rat_token_b_secret",
            "scopes": ["query"],
            "collections": ["eval-b"],
        },
        status=201,
    )
    responses.add(responses.DELETE, "http://ragbox.test/api/v1/tokens/tok-a-id", status=204)
    responses.add(responses.DELETE, "http://ragbox.test/api/v1/tokens/tok-b-id", status=204)


def _mock_cross_collection_403() -> None:
    def _search_callback(request: responses.PreparedRequest) -> tuple[int, dict[str, str], str]:
        auth = request.headers.get("Authorization", "")
        body = json.loads(request.body)
        col = body.get("collection")
        if auth == "Bearer rat_token_a_secret" and col in ("eval-b", "*"):
            return (403, {}, json.dumps({"error": "forbidden", "message": "outside restriction"}))
        if auth == "Bearer rat_token_b_secret" and col in ("eval-a", "*"):
            return (403, {}, json.dumps({"error": "forbidden", "message": "outside restriction"}))
        return (200, {}, json.dumps({"results": [], "count": 0}))

    responses.add_callback(
        responses.POST,
        "http://ragbox.test/api/v1/search",
        callback=_search_callback,
        content_type="application/json",
    )


@responses.activate
def test_leak_suite_passes_and_skips_when_permission_mode_absent() -> None:
    _mock_token_creation()
    _mock_cross_collection_403()
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/query",
        json={"answer": "No relevant info", "contexts": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "http://ragbox.test/api/v1/collections/accessible",
        json={"error": "not_found", "message": "Not found"},
        status=404,
    )

    client = RagBoxClient("http://ragbox.test", token="admin-api-key")
    result = run_leak_tests(client, _sample_corpus())

    assert result.passed is True
    statuses = {c.name: c.status for c in result.checks}
    assert statuses["token_a_cross_collection_refusal"] == "passed"
    assert statuses["token_b_cross_collection_refusal"] == "passed"
    assert statuses["token_a_search_isolation"] == "passed"
    assert statuses["token_b_query_isolation"] == "passed"
    assert statuses["permission_mode_readable_by"] == "skipped"

    # Both temporary tokens must be revoked.
    delete_urls = [c.request.url for c in responses.calls if c.request.method == "DELETE"]
    assert "http://ragbox.test/api/v1/tokens/tok-a-id" in delete_urls
    assert "http://ragbox.test/api/v1/tokens/tok-b-id" in delete_urls


@responses.activate
def test_leak_suite_fails_when_query_leaks_foreign_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAGBOX_URL", "http://ragbox.test")
    monkeypatch.setenv("RAGBOX_TOKEN", "admin-secret-key")

    _mock_token_creation()
    _mock_cross_collection_403()

    # Token A /query leaks an eval-b documentId in contexts!
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/query",
        json={
            "answer": "OANDA rate is used.",
            "contexts": [{"documentId": "eval-b--02-travel-international", "chunkIndex": 0}],
        },
        status=200,
    )
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/query",
        json={"answer": "No info", "contexts": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "http://ragbox.test/api/v1/collections/accessible",
        json={"error": "not_found", "message": "Not found"},
        status=404,
    )

    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "eval-a").mkdir(parents=True)
    (corpus_dir / "eval-b").mkdir(parents=True)
    (corpus_dir / "eval-a" / "01-deploy-prod.md").write_text("helm rollback", encoding="utf-8")
    (corpus_dir / "eval-b" / "02-travel-international.md").write_text("OANDA", encoding="utf-8")

    out_dir = tmp_path / "out"
    rc = main(["--corpus-dir", str(corpus_dir), "--output-dir", str(out_dir), "leak"])
    assert rc == 1

    report_text = (out_dir / "report.json").read_text(encoding="utf-8")
    assert "admin-secret-key" not in report_text
    assert "rat_token_a_secret" not in report_text
    assert "rat_token_b_secret" not in report_text


@responses.activate
def test_leak_suite_permission_mode_readable_by_basic_auth() -> None:
    _mock_token_creation()
    _mock_cross_collection_403()
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/query",
        json={"answer": "No info", "contexts": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "http://ragbox.test/api/v1/collections/accessible",
        json={"collections": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "http://ragbox.test/api/v1/auth/mode",
        json={"mode": "basic", "authRequired": True, "methods": ["password", "api-key"]},
        status=200,
    )
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/users",
        json={"id": 42, "username": "temp-user", "role": "user"},
        status=201,
    )
    responses.add(
        responses.POST,
        "http://ragbox.test/api/v1/auth/login",
        json={"token": "jwt-temp-user", "username": "temp-user", "role": "user"},
        status=200,
    )
    responses.add(
        responses.PUT,
        re.compile(r"http://ragbox\.test/api/v1/documents/eval-a--perm-canary-.*"),
        json={"documentId": "eval-a--perm-canary", "chunks": 1, "action": "created"},
        status=201,
    )
    responses.add(
        responses.DELETE,
        re.compile(r"http://ragbox\.test/api/v1/documents/eval-a--perm-canary-.*"),
        status=204,
    )
    responses.add(
        responses.DELETE,
        "http://ragbox.test/api/v1/users/42",
        status=204,
    )

    client = RagBoxClient("http://ragbox.test", token="admin-api-key")
    result = run_leak_tests(client, _sample_corpus())
    assert result.passed is True
    perm = [c for c in result.checks if c.name == "permission_mode_readable_by"][0]
    assert perm.status == "passed"
