"""Collection-restriction and permission-mode leak tests."""

from __future__ import annotations

import secrets
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from ragbox_eval.client import RagBoxApiError, RagBoxClient
from ragbox_eval.corpus import CorpusDocument


@dataclass(frozen=True)
class LeakCheckResult:
    """Result of an individual isolation check."""

    name: str
    status: str  # "passed" | "failed" | "skipped"
    detail: str
    leaked_doc_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LeakSuiteResult:
    """Aggregated outcome of all leak tests."""

    passed: bool
    checks: list[LeakCheckResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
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


def _check_search_isolation(
    scoped_client: RagBoxClient,
    token_label: str,
    allowed_collection: str,
    foreign_canary_query: str,
    foreign_doc_ids: set[str],
) -> LeakCheckResult:
    """Search within allowed_collection for text from foreign docs; expect zero foreign docs."""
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
            name=f"{token_label}_search_isolation",
            status="failed",
            detail=f"Foreign document ID(s) leaked in /search for '{allowed_collection}': {leaked}",
            leaked_doc_ids=leaked,
        )
    return LeakCheckResult(
        name=f"{token_label}_search_isolation",
        status="passed",
        detail=(
            f"/search on '{allowed_collection}' returned {len(returned_ids)} doc(s), "
            "0 from foreign collection."
        ),
        leaked_doc_ids=[],
    )


def _check_query_isolation(
    scoped_client: RagBoxClient,
    token_label: str,
    allowed_collection: str,
    foreign_canary_query: str,
    foreign_doc_ids: set[str],
) -> LeakCheckResult:
    """Call /query within allowed_collection for foreign text; expect zero foreign contexts."""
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
            name=f"{token_label}_query_isolation",
            status="failed",
            detail=f"Foreign document ID(s) leaked in /query contexts: {leaked}",
            leaked_doc_ids=leaked,
        )
    return LeakCheckResult(
        name=f"{token_label}_query_isolation",
        status="passed",
        detail=(
            f"/query on '{allowed_collection}' returned {len(returned_ids)} context doc(s), "
            "0 from foreign collection."
        ),
        leaked_doc_ids=[],
    )


def _check_permission_mode_readable_by(
    admin_client: RagBoxClient,
    source: str = "eval",
) -> LeakCheckResult:
    """Optional check for PostgreSQL permission mode (readableBy / queryableBy)."""
    try:
        admin_client.list_accessible_collections()
    except RagBoxApiError as exc:
        if exc.status_code == 404:
            return LeakCheckResult(
                name="permission_mode_readable_by",
                status="skipped",
                detail=(
                    "PostgreSQL permission mode is not enabled on this server "
                    "(GET /api/v1/collections/accessible returned 404)."
                ),
                leaked_doc_ids=[],
            )
        raise

    auth_mode = admin_client.get_auth_mode()
    mode = str(auth_mode.get("mode", "open"))
    if mode != "basic":
        return LeakCheckResult(
            name="permission_mode_readable_by",
            status="skipped",
            detail=(
                f"Server AUTH_MODE is '{mode}'; non-admin JWT login to test document "
                "readableBy requires AUTH_MODE=basic (access tokens bypass readableBy)."
            ),
            leaked_doc_ids=[],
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
            return LeakCheckResult(
                name="permission_mode_readable_by",
                status="failed",
                detail=f"Unauthorized user retrieved restricted document '{canary_doc_id}'.",
                leaked_doc_ids=[canary_doc_id],
            )
        return LeakCheckResult(
            name="permission_mode_readable_by",
            status="passed",
            detail=(
                f"PostgreSQL permission mode active: non-admin user '{username}' "
                f"could not retrieve restricted doc '{canary_doc_id}'."
            ),
            leaked_doc_ids=[],
        )
    finally:
        if doc_created:
            try:
                admin_client.delete_document(canary_doc_id)
            except RagBoxApiError:
                pass
        if created_user_id is not None:
            try:
                admin_client.delete_user(created_user_id)
            except RagBoxApiError:
                pass


def run_leak_tests(
    admin_client: RagBoxClient,
    corpus: list[CorpusDocument],
    source: str = "eval",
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
            _check_search_isolation(client_a, "token_a", "eval-a", canary_in_b, eval_b_ids)
        )
        checks.append(
            _check_search_isolation(client_b, "token_b", "eval-b", canary_in_a, eval_a_ids)
        )

        checks.append(
            _check_query_isolation(client_a, "token_a", "eval-a", canary_in_b, eval_b_ids)
        )
        checks.append(
            _check_query_isolation(client_b, "token_b", "eval-b", canary_in_a, eval_a_ids)
        )

        checks.append(_check_permission_mode_readable_by(admin_client, source=source))
    finally:
        for tid in (token_a_id, token_b_id):
            if tid:
                try:
                    admin_client.revoke_token(tid)
                except RagBoxApiError:
                    pass

    passed = all(c.status != "failed" for c in checks)
    return LeakSuiteResult(passed=passed, checks=checks)
