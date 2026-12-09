# ragbox-eval-gate

A retrieval-quality, collection-isolation, and latency evaluation gate for [RAG in a Box](https://github.com/llm4s/rag_in_a_box) (REST API `0.2.0`).

## The Problem

Changes to chunking settings, embedding models, fusion weights, or prompt/retrieval configs can silently break RAG retrieval quality or weaken collection isolation. Without an automated regression gate, those regressions only show up when users complain about bad or leaked answers.

`ragbox-eval-gate` solves this by running a fixed 14-document corpus and 25-question benchmark against a running RAG in a Box server, scoring deterministic retrieval (`hit@k`, `recall@k`, `MRR`) via `/api/v1/search`, verifying collection and permission isolation via scoped `rat_` tokens, and failing CI (`exit 1`) if quality drops beyond a configurable tolerance or any cross-collection leak occurs.

## What the RAG in a Box API Already Gives Us

Verified directly against `rag_in_a_box/admin-ui/public/openapi.yaml` (version `0.2.0`) and `docs/api/{documents,tokens,sync,query,permissions,index}.md`:

- **Idempotent corpus seeding (`PUT /api/v1/documents/{id}`):** Accepts `{content, collection, metadata, source, contentHash, readableBy}` with `{id}` in the URL path (`metadata` values are strings). Setting `"source": "eval"` isolates evaluation documents from other sync sources.
- **Deterministic retrieval (`POST /api/v1/search`):** Accepts `{query, topK, collection}` and returns `results[]` with `documentId`, `chunkIndex`, `score`, `content`, and `metadata` without invoking the LLM.
- **Scoped access tokens (`POST /api/v1/tokens`, `DELETE /api/v1/tokens/{id}`):** Admin credentials can mint short-lived `rat_...` tokens restricted to specific `scopes` (e.g. `["query"]`) and `collections` (e.g. `["eval-a"]`). Note that collection-restricted tokens receive `403 Forbidden` if they omit `collection` (default `*`) or request a foreign collection, so leak checks test both cross-collection `403` refusal and in-scope `200` retrieval isolation.
- **Per-stage query latency (`POST /api/v1/query`):** Accepts `{question, topK, collection}` and returns `contexts[]` plus `metrics` (`embeddingLatencyMs`, `searchLatencyMs`, `llmLatencyMs`, `chunksRetrieved`, `chunksUsed`).
- **Optional PostgreSQL permission mode (`GET /api/v1/collections/accessible`, `readableBy`, `queryableBy`):** Returns `404` when the PostgreSQL permission search index is not enabled. When enabled in `AUTH_MODE=basic`, non-admin user JWTs enforce `readableBy` filtering (whereas `rat_` access tokens are restricted by their `collections` list rather than `readableBy`).

> Note: `rag_in_a_box/docs/api/README.md` does not exist in upstream `rag_in_a_box`; the API reference index lives at `docs/api/index.md` alongside the root `README.md`.

## Installation

Requires Python 3.12+.

```bash
python -m pip install -e ".[dev]"
```

## Configuration

Set environment variables (never commit tokens or keys):

- `RAGBOX_URL` — Server base URL (default: `http://localhost:8080`)
- `RAGBOX_TOKEN` — Bearer credential (`API_KEY`, admin JWT, or `rat_...` token). Note: `seed` needs `documents:write`, while `leak` creates and revokes temporary tokens (`POST/DELETE /api/v1/tokens`), which requires an **admin** credential (unless the server runs in `AUTH_MODE=open` without `API_KEY`).

## How to Run

1. **Seed the evaluation corpus** (14 markdown docs across `eval-a` and `eval-b` under `source: "eval"`):

   ```bash
   ragbox-eval seed
   ```

2. **Record the initial baseline** against a healthy server (`baselines/baseline.json`):

   ```bash
   ragbox-eval update-baseline --top-k 5
   ```

3. **Run the retrieval regression gate** (writes `report.json` and `report.md`; exits `1` if `hit@k`, `recall@k`, or `MRR` drops below `baseline - tolerance`):

   ```bash
   ragbox-eval run --top-k 5 --tolerance 0.05
   ```

4. **Run collection and permission leak tests** (exits `1` on any leak; skips `readableBy` if PostgreSQL permission mode or `AUTH_MODE=basic` is not active):

   ```bash
   ragbox-eval leak
   ```

5. **Run informational latency sampling** (reports `p50` and `p95` of `embeddingLatencyMs`, `searchLatencyMs`, `llmLatencyMs`, and wall-clock time; never fails the gate on latency thresholds):

   ```bash
   ragbox-eval latency --sample 5
   ```

## Running Unit Tests Locally (No Server Required)

All unit tests mock HTTP calls with `responses`:

```bash
ruff check src tests
pytest -v
```

## What Could NOT Be Verified Without a Live Server

The following require a running RAG in a Box instance backed by PostgreSQL + pgvector and configured embedding/LLM providers, so they were **not** executed here:

- Live `PUT /api/v1/documents/{id}` ingestion, chunking counts, and idempotent `unchanged` status under `source="eval"`.
- Actual retrieval scores (`hit@k`, `recall@k`, `MRR`) on the 25 questions in `data/questions.yaml` (no fabricated baseline is committed in `baselines/baseline.json`).
- Live `POST /api/v1/tokens` creation/revocation, live `403` / isolation behavior on `/search` and `/query`, and PostgreSQL permission-mode `readableBy` filtering with `AUTH_MODE=basic`.
- Live `/api/v1/query` latency percentiles (`embeddingLatencyMs`, `searchLatencyMs`, `llmLatencyMs`).

## How AI Was Used

An AI coding assistant was used to inspect the upstream `rag_in_a_box` OpenAPI specification and API documentation, scaffold the `ragbox_eval` Python package, draft the 14 synthetic markdown documents and 25 evaluation questions (including paraphrases and near-duplicate pairs), write the `responses`-mocked unit test suite, and create the GitHub Actions workflow. All endpoint paths, request/response schemas, auth rules, and permission-mode behaviors were cross-checked directly against `openapi.yaml` and `docs/api/*.md`, and unit tests and linting were run locally after edits.
