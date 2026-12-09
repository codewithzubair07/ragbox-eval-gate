"""HTTP client for the RAG in a Box REST API (v0.2.0)."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote, urlsplit

import requests

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
MAX_ERROR_MESSAGE_LEN = 300


def is_local_url(base_url: str) -> bool:
    """Return True if base_url targets a loopback host (localhost, 127.0.0.1, ::1)."""
    hostname = (urlsplit(base_url).hostname or "").lower()
    return hostname in LOCAL_HOSTS


def _truncate_message(message: str, limit: int = MAX_ERROR_MESSAGE_LEN) -> str:
    if len(message) <= limit:
        return message
    return message[: limit - 3] + "..."


class RagBoxApiError(RuntimeError):
    """Raised when the RAG in a Box API returns an HTTP error status."""

    def __init__(self, status_code: int, error_code: str, message: str, path: str) -> None:
        truncated = _truncate_message(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = truncated
        self.path = path
        super().__init__(f"HTTP {status_code} on {path} ({error_code}): {truncated}")


class RagBoxClient:
    """Thin typed client around verified RAG in a Box v0.2.0 endpoints."""

    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        timeout_s: float = 30.0,
        session: requests.Session | None = None,
        insecure: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token.strip() if token and token.strip() else None
        self.timeout_s = timeout_s
        self._session = session or requests.Session()
        self.insecure = insecure
        self._validate_transport()

    def _validate_transport(self) -> None:
        if not self._token or self.insecure:
            return
        parsed = urlsplit(self.base_url)
        scheme = parsed.scheme.lower()
        if scheme == "https":
            return
        if scheme == "http" and is_local_url(self.base_url):
            return
        raise ValueError(
            f"Refusing to send bearer token over insecure URL '{self.base_url}'. "
            "Use https://, a loopback host (localhost, 127.0.0.1, ::1), or pass --insecure."
        )

    def with_token(self, token: str | None) -> RagBoxClient:
        """Return a new client sharing base_url/timeout/insecure using a different credential."""
        return RagBoxClient(
            base_url=self.base_url,
            token=token,
            timeout_s=self.timeout_s,
            insecure=self.insecure,
        )

    def _scrub_token(self, text: str) -> str:
        if self._token and self._token in text:
            return text.replace(self._token, "[REDACTED]")
        return text

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        response = self._session.request(
            method=method,
            url=url,
            headers=self._headers(),
            json=json_body,
            params=params,
            timeout=self.timeout_s,
            allow_redirects=False,
        )
        if 300 <= response.status_code < 400:
            raise RagBoxApiError(
                response.status_code,
                "redirect_blocked",
                "HTTP redirects are disabled.",
                path,
            )
        if response.status_code >= 400:
            error_code = "http_error"
            message = response.text.strip() or response.reason or "Request failed"
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    error_code = str(payload.get("error", error_code))
                    message = str(payload.get("message", message))
            except ValueError:
                pass
            raise RagBoxApiError(
                response.status_code,
                self._scrub_token(error_code),
                self._scrub_token(message),
                path,
            )

        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def _request_json(
        self,
        method: str,
        path: str,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = self._request(method, path, json_body=json_body, params=params)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object from {method} {path}, got {type(payload)}")
        return payload

    def upsert_document(
        self,
        doc_id: str,
        content: str,
        collection: str,
        metadata: dict[str, str] | None = None,
        source: str = "eval",
        readable_by: list[str] | None = None,
    ) -> dict[str, Any]:
        """PUT /api/v1/documents/{id}: idempotent document upsert."""
        body: dict[str, Any] = {
            "content": content,
            "collection": collection,
            "source": source,
        }
        if metadata is not None:
            body["metadata"] = metadata
        if readable_by is not None:
            body["readableBy"] = readable_by
        encoded_id = quote(doc_id, safe="")
        return self._request_json("PUT", f"/api/v1/documents/{encoded_id}", json_body=body)

    def delete_document(self, doc_id: str) -> None:
        """DELETE /api/v1/documents/{id}."""
        encoded_id = quote(doc_id, safe="")
        self._request("DELETE", f"/api/v1/documents/{encoded_id}")

    def search(
        self,
        query: str,
        top_k: int = 5,
        collection: str = "*",
    ) -> dict[str, Any]:
        """POST /api/v1/search: retrieval without LLM answer generation."""
        body: dict[str, Any] = {
            "query": query,
            "topK": top_k,
            "collection": collection,
        }
        return self._request_json("POST", "/api/v1/search", json_body=body)

    def query(
        self,
        question: str,
        top_k: int = 5,
        collection: str = "*",
    ) -> dict[str, Any]:
        """POST /api/v1/query: retrieval plus LLM answer generation and latency metrics."""
        body: dict[str, Any] = {
            "question": question,
            "topK": top_k,
            "collection": collection,
        }
        return self._request_json("POST", "/api/v1/query", json_body=body)

    def create_token(
        self,
        name: str,
        scopes: list[str],
        collections: list[str] | None = None,
        expires_at: str | None = None,
    ) -> dict[str, Any]:
        """POST /api/v1/tokens: create an access token (admin required)."""
        body: dict[str, Any] = {
            "name": name,
            "scopes": scopes,
        }
        if collections is not None:
            body["collections"] = collections
        if expires_at is not None:
            body["expiresAt"] = expires_at
        return self._request_json("POST", "/api/v1/tokens", json_body=body)

    def revoke_token(self, token_id: str) -> None:
        """DELETE /api/v1/tokens/{id}: revoke an access token (admin required)."""
        encoded_id = quote(token_id, safe="")
        self._request("DELETE", f"/api/v1/tokens/{encoded_id}")

    def get_auth_mode(self) -> dict[str, Any]:
        """GET /api/v1/auth/mode: public auth configuration."""
        return self._request_json("GET", "/api/v1/auth/mode")

    def list_accessible_collections(self) -> dict[str, Any]:
        """GET /api/v1/collections/accessible: available only in PostgreSQL permission mode."""
        return self._request_json("GET", "/api/v1/collections/accessible")

    def create_user(self, username: str, password: str, role: str = "user") -> dict[str, Any]:
        """POST /api/v1/users: create a basic-auth user (admin required)."""
        return self._request_json(
            "POST",
            "/api/v1/users",
            json_body={"username": username, "password": password, "role": role},
        )

    def delete_user(self, user_id: int | str) -> None:
        """DELETE /api/v1/users/{id}."""
        encoded_id = quote(str(user_id), safe="")
        self._request("DELETE", f"/api/v1/users/{encoded_id}")

    def login(self, username: str, password: str) -> dict[str, Any]:
        """POST /api/v1/auth/login: exchange basic-auth credentials for a JWT."""
        return self._request_json(
            "POST",
            "/api/v1/auth/login",
            json_body={"username": username, "password": password},
        )
