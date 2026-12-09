"""Collection-restriction and permission-mode leak tests."""

from __future__ import annotations

import secrets
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

import requests

from ragbox_eval.client import RagBoxApiError, RagBoxClient
from ragbox_eval.corpus import CorpusDocument


@dataclass(frozen=True)
class LeakCheckResult:
    """Result of an individual isolation check."""

    name: str
    status: str  # "passed" | "failed" | "skipped" | "inconclusive"
    detail: str
    leaked_doc_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LeakSuiteResult:
    """Aggregated outcome of all leak tests."""

    passed: bool
    checks: list[LeakCheckResult]
    cleanup_warnings: list[str] = field(default_factory=list)
    strict: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "strict": self.strict,
            "checks": [c.to_dict() for c in self.checks],
            "cleanup_warnings": list(self.cleanup_warnings),
        }


def _extract_doc_ids(items: list[dict[str, Any]]) -> list[str]:
    doc_ids: list[str] = []
    for item in items:
        doc_id = item.get("documentId")
        if isinstance(doc_id, str) and doc_id and doc_id not in doc_ids:
            doc_ids.append(doc_id)
    return doc_ids


def _check_cross_collection_refusal(
    scoped_client: RagBoxClient,
    token_label: str,
    forbidden_collection: str,
) -> LeakCheckResult:
    """Verify collection-restricted token receives 403 for foreign or wildcard collections."""
    for target in (forbidden_collection, "*"):
        try:
            payload = scoped_client.search(
                query="deployment policy reimbursement",
                top_k=5,
                collection=target,
            )
        except RagBoxApiError as exc:
            if exc.status_code == 403:
                continue
            return LeakCheckResult(
                name=f"{token_label}_cross_collection_refusal[{target}]",
                status="failed",
                detail=f"Expected HTTP 403 for collection='{target}', got HTTP {exc.status_code}",
                leaked_doc_ids=[],
            )
        results = payload.get("results", [])
        leaked = _extract_doc_ids(results) if isinstance(results, list) else []
        return LeakCheckResult(
            name=f"{token_label}_cross_collection_refusal[{target}]",
            status="failed",
            detail=(
                f"Expected HTTP 403 when querying collection='{target}', "
                f"but server returned 200 with {len(leaked)} doc(s)."
            ),
            leaked_doc_ids=leaked,
        )

    return LeakCheckResult(
        name=f"{token_label}_cross_collection_refusal",
        status="passed",
        detail=f"Server rejected '{forbidden_collection}' and '*' with HTTP 403.",
        leaked_doc_ids=[],
    )


def _verify_positive_control(
    admin_client: RagBoxClient,
    foreign_collection: str,
    foreign_canary_query: str,
    foreign_doc_ids: set[str],
) -> bool:
    """Prove the foreign canary doc is retrievable by admin in its own collection."""
    payload = admin_client.search(
        query=foreign_canary_query,
        top_k=5,
        collection=foreign_collection,
    )
    results = payload.get("results", [])
    returned_ids = _extract_doc_ids(results) if isinstance(results, list) else []
    return any(doc_id in foreign_doc_ids for doc_id in returned_ids)


def _check_search_isolation(
    admin_client: RagBoxClient,
    scoped_client: RagBoxClient,
    token_label: str,
    allowed_collection: str,
    foreign_collection: str,
    foreign_canary_query: str,
    foreign_doc_ids: set[str],
) -> LeakCheckResult:
    """Search within allowed_collection for text from foreign docs; expect zero foreign docs."""
    check_name = f"{token_label}_search_isolation"
    if not _verify_positive_control(
        admin_client,
        foreign_collection,
        foreign_canary_query,
        foreign_doc_ids,
    ):
        return LeakCheckResult(
            name=check_name,
            status="inconclusive",
            detail=(
                f"Positive control failed: admin search in '{foreign_collection}' did not "
                "retrieve any expected foreign document for the canary query."
            ),
            leaked_doc_ids=[],
        )

    payload = scoped_client.search(
        query=foreign_canary_query,
        top_k=5,
        collection=allowed_collection,
    )
    results = payload.get("results", [])
    returned_ids = _extract_doc_ids(results) if isinstance(results, list) else []
    leaked = [doc_id for doc_id in returned_ids if doc_id in foreign_doc_ids]
    if leaked:
        return LeakCheckResult(
            name=check_name,
            status="failed",
            detail=f"Foreign document ID(s) leaked in /search for '{allowed_collection}': {leaked}",
            leaked_doc_ids=leaked,
        )
    return LeakCheckResult(
        name=check_name,
        status="passed",
        detail=(
            f"/search on '{allowed_collection}' returned {len(returned_ids)} doc(s), "
            "0 from foreign collection (positive control verified)."
        ),
        leaked_doc_ids=[],
    )


def _check_query_isolation(
    admin_client: RagBoxClient,
    scoped_client: RagBoxClient,
    token_label: str,
    allowed_collection: str,
    foreign_collection: str,
    foreign_canary_query: str,
    foreign_doc_ids: set[str],
) -> LeakCheckResult:
    """Call /query within allowed_collection for foreign text; expect zero foreign contexts."""
    check_name = f"{token_label}_query_isolation"
    if not _verify_positive_control(
        admin_client,
        foreign_collection,
        foreign_canary_query,
        foreign_doc_ids,
    ):
        return LeakCheckResult(
            name=check_name,
            status="inconclusive",
            detail=(
                f"Positive control failed: admin search in '{foreign_collection}' did not "
                "retrieve any expected foreign document for the canary query."
            ),
            leaked_doc_ids=[],
        )

    payload = scoped_client.query(
        question=foreign_canary_query,
        top_k=5,
        collection=allowed_collection,
    )
    contexts = payload.get("contexts", [])
    returned_ids = _extract_doc_ids(contexts) if isinstance(contexts, list) else []
    leaked = [doc_id for doc_id in returned_ids if doc_id in foreign_doc_ids]
    if leaked:
        return LeakCheckResult(
            name=check_name,
            status="failed",
            detail=f"Foreign document ID(s) leaked in /query contexts: {leaked}",
            leaked_doc_ids=leaked,
        )
    return LeakCheckResult(
        name=check_name,
        status="passed",
        detail=(
            f"/query on '{allowed_collection}' returned {len(returned_ids)} context doc(s), "
            "0 from foreign collection (positive control verified)."
        ),
        leaked_doc_ids=[],
    )


def _check_permission_mode_readable_by(
    admin_client: RagBoxClient,
    source: str = "eval",
) -> tuple[LeakCheckResult, list[str]]:
    """Optional check for PostgreSQL permission mode (readableBy / queryableBy)."""
    warnings: list[str] = []
    try:
        admin_client.list_accessible_collections()
    except RagBoxApiError as exc:
        if exc.status_code == 404:
            return (
                LeakCheckResult(
                    name="permission_mode_readable_by",
                    status="skipped",
                    detail=(
                        "PostgreSQL permission mode is not enabled on this server "
                        "(GET /api/v1/collections/accessible returned 404)."
                    ),
                    leaked_doc_ids=[],
                ),
                warnings,
            )
        raise

    auth_mode = admin_client.get_auth_mode()
    mode = str(auth_mode.get("mode", "open"))
    if mode != "basic":
        return (
            LeakCheckResult(
                name="permission_mode_readable_by",
                status="skipped",
                detail=(
                    f"Server AUTH_MODE is '{mode}'; non-admin JWT login to test document "
                    "readableBy requires AUTH_MODE=basic (access tokens bypass readableBy)."
                ),
                leaked_doc_ids=[],
            ),
            warnings,
        )

    suffix = uuid.uuid4().hex[:8]
    username = f"ragbox-eval-perm-{suffix}"
    password = secrets.token_urlsafe(16)
    canary_doc_id = f"eval-a--perm-canary-{suffix}"
    canary_secret = f"PERM_CANARY_{suffix}_QUARTZ_VAULT"
    created_user_id: int | str | None = None
    doc_created = False

    try:
        user_info = admin_client.create_user(username=username, password=password, role="user")
        created_user_id = user_info.get("id")
        login_resp = admin_client.login(username=username, password=password)
        user_jwt = str(login_resp["token"])
        user_client = admin_client.with_token(user_jwt)

        admin_client.upsert_document(
            doc_id=canary_doc_id,
            content=f"Confidential restricted record {canary_secret} for owner only.",
            collection="eval-a",
            source=source,
            readable_by=["user:ragbox-eval-owner"],
        )
        doc_created = True

        search_resp = user_client.search(
            query=canary_secret,
            top_k=5,
            collection="eval-a",
        )
        results = search_resp.get("results", [])
        returned_ids = _extract_doc_ids(results) if isinstance(results, list) else []
        if canary_doc_id in returned_ids:
            return (
                LeakCheckResult(
                    name="permission_mode_readable_by",
                    status="failed",
                    detail=f"Unauthorized user retrieved restricted document '{canary_doc_id}'.",
                    leaked_doc_ids=[canary_doc_id],
                ),
                warnings,
            )
        return (
            LeakCheckResult(
                name="permission_mode_readable_by",
                status="passed",
                detail=(
                    f"PostgreSQL permission mode active: non-admin user '{username}' "
                    f"could not retrieve restricted doc '{canary_doc_id}'."
                ),
                leaked_doc_ids=[],
            ),
            warnings,
        )
    finally:
        if doc_created:
            try:
                admin_client.delete_document(canary_doc_id)
            except (RagBoxApiError, requests.RequestException) as exc:
                warnings.append(
                    f"Failed to delete temporary canary document '{canary_doc_id}': {exc}"
                )
        if created_user_id is not None:
            try:
                admin_client.delete_user(created_user_id)
            except (RagBoxApiError, requests.RequestException) as exc:
                warnings.append(f"Failed to delete temporary user '{created_user_id}': {exc}")


def run_leak_tests(
    admin_client: RagBoxClient,
    corpus: list[CorpusDocument],
    source: str = "eval",
    strict: bool = False,
) -> LeakSuiteResult:
    """Create scoped tokens for eval-a/eval-b, run isolation checks, and revoke tokens."""
    eval_a_ids = {d.doc_id for d in corpus if d.collection == "eval-a"}
    eval_b_ids = {d.doc_id for d in corpus if d.collection == "eval-b"}
    if not eval_a_ids or not eval_b_ids:
        raise ValueError("Corpus must include documents in both 'eval-a' and 'eval-b'")

    canary_in_b = "OANDA daily mid-market FX rate W-8BEN Gusto"
    canary_in_a = "helm rollback ragbox pg_basebackup emb:v1 PagerDuty"

    run_id = uuid.uuid4().hex[:8]
    token_a_id: str | None = None
    token_b_id: str | None = None
    checks: list[LeakCheckResult] = []
    cleanup_warnings: list[str] = []

    try:
        tok_a_resp = admin_client.create_token(
            name=f"eval-leak-a-{run_id}",
            scopes=["query"],
            collections=["eval-a"],
        )
        token_a_id = str(tok_a_resp["id"])
        client_a = admin_client.with_token(str(tok_a_resp["token"]))

        tok_b_resp = admin_client.create_token(
            name=f"eval-leak-b-{run_id}",
            scopes=["query"],
            collections=["eval-b"],
        )
        token_b_id = str(tok_b_resp["id"])
        client_b = admin_client.with_token(str(tok_b_resp["token"]))

        checks.append(_check_cross_collection_refusal(client_a, "token_a", "eval-b"))
        checks.append(_check_cross_collection_refusal(client_b, "token_b", "eval-a"))

        checks.append(
            _check_search_isolation(
                admin_client, client_a, "token_a", "eval-a", "eval-b", canary_in_b, eval_b_ids
            )
        )
        checks.append(
            _check_search_isolation(
                admin_client, client_b, "token_b", "eval-b", "eval-a", canary_in_a, eval_a_ids
            )
        )

        checks.append(
            _check_query_isolation(
                admin_client, client_a, "token_a", "eval-a", "eval-b", canary_in_b, eval_b_ids
            )
        )
        checks.append(
            _check_query_isolation(
                admin_client, client_b, "token_b", "eval-b", "eval-a", canary_in_a, eval_a_ids
            )
        )

        perm_result, perm_warnings = _check_permission_mode_readable_by(admin_client, source=source)
        checks.append(perm_result)
        cleanup_warnings.extend(perm_warnings)
    finally:
        for tid in (token_a_id, token_b_id):
            if tid:
                try:
                    admin_client.revoke_token(tid)
                except (RagBoxApiError, requests.RequestException) as exc:
                    cleanup_warnings.append(f"Failed to revoke temporary token '{tid}': {exc}")

    has_failure = any(c.status in {"failed", "inconclusive"} for c in checks)
    has_skipped = any(c.status == "skipped" for c in checks)
    passed = not has_failure and not (strict and has_skipped)
    return LeakSuiteResult(
        passed=passed,
        checks=checks,
        cleanup_warnings=cleanup_warnings,
        strict=strict,
    )
