# Staging Deployment Runbook

Staging releases use a direct rolling update in the `staging-eu-west` cluster without canary traffic splitting.

- Run `helm upgrade --install ragbox-staging charts/ragbox -f values-staging.yaml`.
- Canary shifting is skipped in staging; new pods replace old pods with `maxSurge: 1` and `maxUnavailable: 0`.
- After pods become ready, run the automated smoke suite via `pytest -m smoke` against `https://staging.internal`.
- If the smoke suite fails, freeze deployments and file a blocking ticket in Jira project `PLAT`.
