"""Unit tests for RagBoxClient transport security, redirect handling, and error truncation."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests
import responses

from ragbox_eval.cli import main
from ragbox_eval.client import MAX_ERROR_MESSAGE_LEN, RagBoxApiError, RagBoxClient, is_local_url


def test_is_local_url() -> None:
    assert is_local_url("http://localhost:8080") is True
    assert is_local_url("http://127.0.0.1:8080") is True
    assert is_local_url("http://[::1]:8080") is True
    assert is_local_url("http://ragbox.example:8080") is False


def test_client_refuses_token_over_remote_http_unless_insecure() -> None:
    secret = "rat_secret_token_never_leak"
    with pytest.raises(ValueError, match="insecure URL") as exc_info:
        RagBoxClient("http://ragbox.example:8080", token=secret)
    assert secret not in str(exc_info.value)

    # Loopback hosts and https:// are allowed without --insecure.
    for allowed_url in (
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://[::1]:8080",
        "https://ragbox.example",
    ):
        client = RagBoxClient(allowed_url, token=secret)
        assert client.base_url == allowed_url

    # Unauthenticated http:// is allowed; upgrading via with_token still enforces HTTPS.
    unauth = RagBoxClient("http://ragbox.example:8080", token=None)
    with pytest.raises(ValueError, match="insecure URL"):
        unauth.with_token(secret)

    # Explicit insecure=True allows remote http:// and propagates through with_token.
    insecure_client = RagBoxClient("http://ragbox.example:8080", token=secret, insecure=True)
    derived = insecure_client.with_token("rat_other_token")
    assert derived.insecure is True


def test_cli_refuses_remote_http_with_token_unless_insecure_flag(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    secret = "rat_cli_secret_value"
    monkeypatch.setenv("RAGBOX_URL", "http://remote.ragbox.example")
    monkeypatch.setenv("RAGBOX_TOKEN", secret)

    rc = main(["seed"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "--insecure" in captured.err
    assert secret not in captured.err
    assert secret not in captured.out


@responses.activate
def test_cli_insecure_flag_allows_remote_http(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("RAGBOX_URL", "http://remote.ragbox.example")
    monkeypatch.setenv("RAGBOX_TOKEN", "rat_cli_secret_value")

    corpus_dir = tmp_path / "corpus"
    (corpus_dir / "eval-a").mkdir(parents=True)
    (corpus_dir / "eval-a" / "doc1.md").write_text("# Doc 1", encoding="utf-8")

    responses.add(
        responses.PUT,
        "http://remote.ragbox.example/api/v1/documents/eval-a--doc1",
        json={"documentId": "eval-a--doc1", "chunks": 1, "action": "created"},
        status=201,
    )

    rc = main(["--insecure", "--corpus-dir", str(corpus_dir), "seed"])
    assert rc == 0


def test_client_disables_redirects_in_session_call() -> None:
    fake_response = MagicMock(spec=requests.Response)
    fake_response.status_code = 200
    fake_response.content = b'{"mode": "open"}'
    fake_response.json.return_value = {"mode": "open"}

    session = MagicMock(spec=requests.Session)
    session.request.return_value = fake_response

    client = RagBoxClient("https://ragbox.example", token="secret", session=session)
    data = client.get_auth_mode()
    assert data == {"mode": "open"}
    _, kwargs = session.request.call_args
    assert kwargs["allow_redirects"] is False


@responses.activate
def test_client_blocks_redirect_responses() -> None:
    responses.add(
        responses.GET,
        "https://ragbox.example/api/v1/auth/mode",
        status=302,
        headers={"Location": "https://evil.example/steal"},
    )
    client = RagBoxClient("https://ragbox.example", token="secret")
    with pytest.raises(RagBoxApiError) as exc_info:
        client.get_auth_mode()
    assert exc_info.value.status_code == 302
    assert exc_info.value.error_code == "redirect_blocked"


@responses.activate
def test_client_truncates_error_text_and_redacts_token() -> None:
    secret = "rat_super_secret_xyz"
    long_msg = f"Bearer {secret} failed: " + ("x" * 500)
    responses.add(
        responses.POST,
        "https://ragbox.example/api/v1/search",
        json={"error": "bad_request", "message": long_msg},
        status=400,
    )
    client = RagBoxClient("https://ragbox.example", token=secret)
    with pytest.raises(RagBoxApiError) as exc_info:
        client.search("hello")

    err: Any = exc_info.value
    assert len(err.message) == MAX_ERROR_MESSAGE_LEN
    assert err.message.endswith("...")
    assert secret not in err.message
    assert secret not in str(err)
    assert "[REDACTED]" in err.message
