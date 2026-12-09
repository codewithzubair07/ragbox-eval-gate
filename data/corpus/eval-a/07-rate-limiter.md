# API Gateway Rate Limiting

Public and partner endpoints are protected at the edge gateway using a distributed token bucket.

- Standard callers are capped at 120 requests per minute per client IP with a burst allowance of 30 requests.
- Exceeding the bucket returns HTTP `429 Too Many Requests` along with `Retry-After`, `X-RateLimit-Limit`, and `X-RateLimit-Remaining` headers.
- Authentication endpoints (`/api/v1/auth/login`) enforce a stricter limit of 10 failed attempts per 5-minute window.
