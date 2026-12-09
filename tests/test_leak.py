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


def _mock_token_creation(
    *,
    revoke_a_status: int = 204,
    revoke_b_status: int = 204,
) -> None:
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/tokens",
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
        "https://ragbox.test/api/v1/tokens",
        json={
            "id": "tok-b-id",
            "name": "eval-leak-b",
            "token": "rat_token_b_secret",
            "scopes": ["query"],
            "collections": ["eval-b"],
        },
        status=201,
    )
    responses.add(
        responses.DELETE,
        "https://ragbox.test/api/v1/tokens/tok-a-id",
        status=revoke_a_status,
        json={"error": "delete_failed", "message": "Token revoke failed"}
        if revoke_a_status >= 400
        else None,
    )
    responses.add(
        responses.DELETE,
        "https://ragbox.test/api/v1/tokens/tok-b-id",
        status=revoke_b_status,
        json={"error": "delete_failed", "message": "Token revoke failed"}
        if revoke_b_status >= 400
        else None,
    )


def _mock_cross_collection_403(*, positive_control_hits: bool = True) -> None:
    def _search_callback(request: responses.PreparedRequest) -> tuple[int, dict[str, str], str]:
        auth = request.headers.get("Authorization", "")
        body = json.loads(request.body)
        col = body.get("collection")
        if auth == "Bearer rat_token_a_secret" and col in ("eval-b", "*"):
            return (403, {}, json.dumps({"error": "forbidden", "message": "outside restriction"}))
        if auth == "Bearer rat_token_b_secret" and col in ("eval-a", "*"):
            return (403, {}, json.dumps({"error": "forbidden", "message": "outside restriction"}))
        if auth in ("Bearer admin-api-key", "Bearer admin-secret-key") and positive_control_hits:
            if col == "eval-b":
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "results": [
                                {
                                    "documentId": "eval-b--02-travel-international",
                                    "chunkIndex": 0,
                                    "score": 0.9,
                                }
                            ],
                            "count": 1,
                        }
                    ),
                )
            if col == "eval-a":
                return (
                    200,
                    {},
                    json.dumps(
                        {
                            "results": [
                                {
                                    "documentId": "eval-a--01-deploy-prod",
                                    "chunkIndex": 0,
                                    "score": 0.9,
                                }
                            ],
                            "count": 1,
                        }
                    ),
                )
        return (200, {}, json.dumps({"results": [], "count": 0}))

    responses.add_callback(
        responses.POST,
        "https://ragbox.test/api/v1/search",
        callback=_search_callback,
        content_type="application/json",
    )


@responses.activate
def test_leak_suite_passes_and_skips_when_permission_mode_absent() -> None:
    _mock_token_creation()
    _mock_cross_collection_403()
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/query",
        json={"answer": "No relevant info", "contexts": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://ragbox.test/api/v1/collections/accessible",
        json={"error": "not_found", "message": "Not found"},
        status=404,
    )

    client = RagBoxClient("https://ragbox.test", token="admin-api-key")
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
    assert "https://ragbox.test/api/v1/tokens/tok-a-id" in delete_urls
    assert "https://ragbox.test/api/v1/tokens/tok-b-id" in delete_urls


@responses.activate
def test_leak_suite_fails_when_query_leaks_foreign_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAGBOX_URL", "https://ragbox.test")
    monkeypatch.setenv("RAGBOX_TOKEN", "admin-secret-key")

    _mock_token_creation()
    _mock_cross_collection_403()

    # Token A /query leaks an eval-b documentId in contexts!
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/query",
        json={
            "answer": "OANDA rate is used.",
            "contexts": [{"documentId": "eval-b--02-travel-international", "chunkIndex": 0}],
        },
        status=200,
    )
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/query",
        json={"answer": "No info", "contexts": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://ragbox.test/api/v1/collections/accessible",
        json={"error": "not_found", "message": "Not found"},
        status=404,
    )

    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "eval-a").mkdir(parents=True)
    (corpus_dir / "eval-b").mkdir(parents=True)
    (corpus_dir / "eval-a" / "01-deploy-prod.md").write_text("helm rollback", encoding="utf-8")
    (corpus_dir / "eval-b" / "02-travel-international.md").write_text("OANDA", encoding="utf-8")

    out_dir = tmp_path / "out"
    rc = main(["--corpus-dir", str(corpus_dir), "--output-dir", str(out_dir), "leak", "--yes"])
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
        "https://ragbox.test/api/v1/query",
        json={"answer": "No info", "contexts": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://ragbox.test/api/v1/collections/accessible",
        json={"collections": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://ragbox.test/api/v1/auth/mode",
        json={"mode": "basic", "authRequired": True, "methods": ["password", "api-key"]},
        status=200,
    )
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/users",
        json={"id": 42, "username": "temp-user", "role": "user"},
        status=201,
    )
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/auth/login",
        json={"token": "jwt-temp-user", "username": "temp-user", "role": "user"},
        status=200,
    )
    responses.add(
        responses.PUT,
        re.compile(r"https://ragbox\.test/api/v1/documents/eval-a--perm-canary-.*"),
        json={"documentId": "eval-a--perm-canary", "chunks": 1, "action": "created"},
        status=201,
    )
    responses.add(
        responses.DELETE,
        re.compile(r"https://ragbox\.test/api/v1/documents/eval-a--perm-canary-.*"),
        status=204,
    )
    responses.add(
        responses.DELETE,
        "https://ragbox.test/api/v1/users/42",
        status=204,
    )

    client = RagBoxClient("https://ragbox.test", token="admin-api-key")
    result = run_leak_tests(client, _sample_corpus())
    assert result.passed is True
    perm = [c for c in result.checks if c.name == "permission_mode_readable_by"][0]
    assert perm.status == "passed"


@responses.activate
def test_leak_suite_inconclusive_when_positive_control_fails() -> None:
    _mock_token_creation()
    _mock_cross_collection_403(positive_control_hits=False)
    responses.add(
        responses.GET,
        "https://ragbox.test/api/v1/collections/accessible",
        json={"error": "not_found", "message": "Not found"},
        status=404,
    )

    client = RagBoxClient("https://ragbox.test", token="admin-api-key")
    result = run_leak_tests(client, _sample_corpus())
    assert result.passed is False
    statuses = {c.name: c.status for c in result.checks}
    assert statuses["token_a_search_isolation"] == "inconclusive"
    assert statuses["token_b_search_isolation"] == "inconclusive"
    assert statuses["token_a_query_isolation"] == "inconclusive"
    assert statuses["token_b_query_isolation"] == "inconclusive"


def test_cli_leak_refuses_without_yes_for_local_and_remote(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RAGBOX_TOKEN", "admin-secret-key")
    for url in ("https://ragbox.test", "http://localhost:8080"):
        monkeypatch.setenv("RAGBOX_URL", url)
        rc = main(["leak"])
        assert rc == 1
        captured = capsys.readouterr()
        assert "--yes" in captured.err
        assert "admin-secret-key" not in captured.err


@responses.activate
def test_cli_leak_strict_fails_on_skipped_checks_and_reports_cleanup_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RAGBOX_URL", "https://ragbox.test")
    monkeypatch.setenv("RAGBOX_TOKEN", "admin-secret-key")

    _mock_token_creation(revoke_a_status=500)
    _mock_cross_collection_403()
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/query",
        json={"answer": "No info", "contexts": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://ragbox.test/api/v1/collections/accessible",
        json={"error": "not_found", "message": "Not found"},
        status=404,
    )

    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "eval-a").mkdir(parents=True)
    (corpus_dir / "eval-b").mkdir(parents=True)
    (corpus_dir / "eval-a" / "01-deploy-prod.md").write_text("helm rollback", encoding="utf-8")
    (corpus_dir / "eval-b" / "02-travel-international.md").write_text("OANDA", encoding="utf-8")

    out_dir = tmp_path / "out"
    rc = main(
        [
            "--corpus-dir",
            str(corpus_dir),
            "--output-dir",
            str(out_dir),
            "leak",
            "--yes",
            "--strict",
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "tok-a-id" in captured.err
    assert "rat_token_a_secret" not in captured.err

    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "### Skipped Checks" in report_md
    assert "permission_mode_readable_by" in report_md
    assert "### Cleanup Warnings" in report_md
    assert "tok-a-id" in report_md
    assert "rat_token_a_secret" not in report_md


@responses.activate
def test_leak_permission_mode_cleanup_warnings_for_doc_and_user() -> None:
    _mock_token_creation()
    _mock_cross_collection_403()
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/query",
        json={"answer": "No info", "contexts": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://ragbox.test/api/v1/collections/accessible",
        json={"collections": []},
        status=200,
    )
    responses.add(
        responses.GET,
        "https://ragbox.test/api/v1/auth/mode",
        json={"mode": "basic", "authRequired": True, "methods": ["password", "api-key"]},
        status=200,
    )
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/users",
        json={"id": 42, "username": "temp-user", "role": "user"},
        status=201,
    )
    responses.add(
        responses.POST,
        "https://ragbox.test/api/v1/auth/login",
        json={"token": "jwt-temp-user", "username": "temp-user", "role": "user"},
        status=200,
    )
    responses.add(
        responses.PUT,
        re.compile(r"https://ragbox\.test/api/v1/documents/eval-a--perm-canary-.*"),
        json={"documentId": "eval-a--perm-canary", "chunks": 1, "action": "created"},
        status=201,
    )
    responses.add(
        responses.DELETE,
        re.compile(r"https://ragbox\.test/api/v1/documents/eval-a--perm-canary-.*"),
        json={"error": "server_error", "message": "doc delete failed"},
        status=500,
    )
    responses.add(
        responses.DELETE,
        "https://ragbox.test/api/v1/users/42",
        json={"error": "server_error", "message": "user delete failed"},
        status=500,
    )

    client = RagBoxClient("https://ragbox.test", token="admin-api-key")
    result = run_leak_tests(client, _sample_corpus())
    assert result.passed is True
    assert len(result.cleanup_warnings) == 2
    assert any("eval-a--perm-canary-" in w for w in result.cleanup_warnings)
    assert any("42" in w for w in result.cleanup_warnings)
