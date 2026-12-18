# FBBP RAG Data Governance

This document defines the job-ready data governance contract for `llm-rag-knowledge-base`, the private RAG backend used by the FBBP Agent Control Plane and MCP tool plane.

## Canonical Dataset Name

The public project and database name is **FBBP**.

Historical lowercase `fbtp` strings can still appear in older file paths, sample filenames, or compatibility notes, but the public narrative, release summaries, and deployment examples should use FBBP.

## Canonical Prepared Dataset

Prepared RAG-ready data lives under:

```text
data/schema_tables_rag_ready/
```

Current summary:

```json
{
  "table_count": 31,
  "raw_record_count": 86564,
  "protein_card_count": 1996,
  "interaction_card_count": 1996,
  "protein_card_v2_count": 1996,
  "interaction_card_v2_count": 1996,
  "relationship_count": 15
}
```

Important files:

- `data/schema_tables_rag_ready/summary.json`
- `data/schema_tables_rag_ready/raw_records.jsonl`
- `data/schema_tables_rag_ready/protein_cards.jsonl`
- `data/schema_tables_rag_ready/interaction_cards.jsonl`
- `data/schema_tables_rag_ready/protein_cards_v2.jsonl`
- `data/schema_tables_rag_ready/interaction_cards_v2.jsonl`
- `data/schema_tables_rag_ready/fk_report.json`

## Ingest Contract

Each ingestable row or chunk should preserve:

- `source`
- `chunk_id`
- `record_type`
- domain metadata used by filters
- provenance fields from the schema-table export

The ingest path is idempotent: records are de-duplicated by `source + chunk_id`.

## Eval Contract

Smoke regression eval uses:

```text
data/eval_template.jsonl
```

Formal eval pack uses:

```text
data/eval_packs/formal_eval_pack.jsonl
```

Extended eval pack uses:

```text
data/eval_packs/extended_eval_pack.jsonl
```

The formal pack is designed to stay aligned with the currently prepared FBBP corpus itself, not with the separate benchmark repo.

Pack manifest:

```text
data/eval_packs/formal_eval_pack_manifest.json
```

Current checked-in output directory:

```text
reports/latest/
```

Required eval artifacts:

- `offline_eval_results.jsonl`
- `offline_eval_results.csv`
- `offline_eval_results.md`
- `offline_eval_summary.json`
- `offline_eval_summary.md`
- `offline_eval_summary.png`
- `offline_eval_slice_summary.json`
- `offline_eval_slice_summary.md`

Required formal eval artifacts:

- `reports/formal_eval/latest/offline_eval_results.jsonl`
- `reports/formal_eval/latest/offline_eval_results.csv`
- `reports/formal_eval/latest/offline_eval_results.md`
- `reports/formal_eval/latest/offline_eval_summary.json`
- `reports/formal_eval/latest/offline_eval_summary.md`
- `reports/formal_eval/latest/offline_eval_summary.png`
- `reports/formal_eval/latest/offline_eval_slice_summary.json`
- `reports/formal_eval/latest/offline_eval_slice_summary.md`

Required extended eval artifacts:

- `reports/extended_eval/latest/offline_eval_results.jsonl`
- `reports/extended_eval/latest/offline_eval_results.csv`
- `reports/extended_eval/latest/offline_eval_results.md`
- `reports/extended_eval/latest/offline_eval_summary.json`
- `reports/extended_eval/latest/offline_eval_summary.md`
- `reports/extended_eval/latest/offline_eval_summary.png`
- `reports/extended_eval/latest/offline_eval_slice_summary.json`
- `reports/extended_eval/latest/offline_eval_slice_summary.md`

Formal eval runtime defaults:

- `PGHOST=127.0.0.1`
- `RERANKER_ENABLED=0`
- `ANSWER_MODE=extractive`

Current summary:

```json
{
  "samples": 25,
  "answer_rate": 1.0,
  "error_rate": 0.0,
  "avg_answer_keyword_hit_rate": 0.9733,
  "avg_source_hit_rate": 1.0
}
```

Current checked-in formal pack target:

```json
{
  "smoke_samples": 25,
  "formal_samples": 120,
  "extended_samples": 300,
  "combined_samples": 325
}
```

## Release Gate

CI-style release gate components:

- `.github/workflows/fbbp-rag-release-gate.yml`
- `python scripts\build_formal_eval_pack.py`
- `python scripts\build_eval_slice_summary.py`
- `python scripts\run_formal_eval.py`
- `python scripts\build_formal_eval_slice_summary.py`
- `python scripts\run_extended_eval.py`
- `python scripts\build_extended_eval_slice_summary.py`
- `python scripts\final_release_check.py`

Run:

```powershell
python scripts\final_release_check.py --require-docker-live
```

The release gate checks:

- FBBP data summary exists and has non-zero records.
- RAG-ready JSONL card files exist.
- Offline eval outputs exist and report stable lightweight regression metrics.
- Formal eval outputs exist and report broader portfolio-facing quality metrics.
- Extended eval outputs exist as non-blocking wider internal evidence.
- `offline_eval_slice_summary.json` exists and covers both record-type and tag slices.
- `formal_eval_pack_manifest.json` exists and proves the formal pack composition.
- Docker Compose is syntactically valid.
- API auth/CORS/local-path controls are documented.
- Five-minute demo and quickstart assets exist.
- Public naming uses FBBP.

## Production Boundary

This repo is the RAG backend, not the public agent product. In the job-ready architecture:

- `llm-rag-knowledge-base` owns ingest, retrieval, API, and offline eval.
- `fbbp-mcp-rag-server` owns tool-plane exposure.
- `fbbp-research-workbench` owns agent control-plane routing, A2A, memory, and portfolio dashboard.
