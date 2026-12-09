# Redis Embedding Cache Eviction Spec

The query service caches dense query embeddings in Redis to cut duplicate embedding API calls.

- Cache entries use a fixed 6-hour TTL (`21600` seconds) keyed by `sha256(model_id + ":" + normalized_query)`.
- The Redis cluster enforces `maxmemory 4gb` with the `allkeys-lru` eviction policy.
- Whenever `EMBEDDING_MODEL` changes, operators must flush key prefix `emb:v1:*` before re-enabling traffic.
- Target cache hit ratio during business hours is at least 35%.
