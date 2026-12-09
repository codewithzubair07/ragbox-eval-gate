# Access Token Rotation Policy

Service integrations authenticate with `rat_` access tokens scoped to specific collections.

- Every non-ephemeral `rat_` token must be rotated every 90 days by an administrator.
- Create the replacement token with `POST /api/v1/tokens`, deploy the secret to Vault path `kv/ragbox/tokens`, and verify health checks pass.
- Revoke the retired token immediately via `DELETE /api/v1/tokens/{id}` and confirm `lastUsedAt` stops advancing.
- Never grant the `admin` scope to ingestion pipelines; restrict ingesters to `documents:write`, `sync:read`, and `sync:write`.
