# Production Deployment Runbook

Production releases use blue-green traffic shifting in the `prod-us-east` cluster.

- Run `helm upgrade --install ragbox charts/ragbox -f values-prod.yaml`.
- Route 10% canary traffic to the green deployment for 15 minutes while watching HTTP 5xx error rates and p95 latency.
- Promote 100% traffic only after zero critical alerts fire during the canary window.
- If error budget burn exceeds 2%, execute `helm rollback ragbox` immediately and notify `#release-ops`.
