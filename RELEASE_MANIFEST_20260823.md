# Curated Release Manifest - 2026-08-23

This release contains the public FBBP RAG engine, retrieval experiments, evaluation scripts, service configuration, and auditable reports.

Included:

- `src/ragkb/`: ingestion, pgvector storage, dense/lexical/hybrid retrieval, RRF, reranking, LangGraph workflow, answer quality checks, and citation handling.
- `scripts/`, `configs/`, `tests/`, `docs/`, evaluation packs, and selected benchmark summaries.
- `.env.example`, Docker configuration, and public release metadata.

Excluded by repository rules:

- `.env` files, credentials, virtual environments, caches, database files, local Milvus stores, raw/private data snapshots, and model artifacts.
- Large generated schema-table exports and binary experiment stores.

The public package is designed to run against a user-provided PostgreSQL/pgvector instance or configured compatible backend.
