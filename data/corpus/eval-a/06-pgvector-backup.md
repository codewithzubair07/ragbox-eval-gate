# PostgreSQL and pgvector Backup SOP

Vector indexes and document metadata live in PostgreSQL 15 with the `pgvector` extension.

- Full physical backups run nightly at 02:00 UTC using `pg_basebackup` compressed with `zstd`.
- Continuous WAL archiving writes segments every 60 seconds to `s3://ops-pg-wal/ragbox/`.
- Point-in-time recovery drills run every Sunday at 06:00 UTC in an isolated sandbox and verify `vectorCount` matches production.
