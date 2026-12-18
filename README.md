[**English**](./README.md) | [中文](./README_CN.md)

# LLM RAG Knowledge Base

[![Repository quality](https://github.com/changyufei222/llm-rag-knowledge-base/actions/workflows/repository-quality.yml/badge.svg)](https://github.com/changyufei222/llm-rag-knowledge-base/actions/workflows/repository-quality.yml)
[![Release](https://img.shields.io/github/v/release/changyufei222/llm-rag-knowledge-base?display_name=tag)](https://github.com/changyufei222/llm-rag-knowledge-base/releases)
[![Citation](https://img.shields.io/badge/citation-CITATION.cff-2f6f9f.svg)](./CITATION.cff)

A production-shaped FBBP RAG engine with hybrid retrieval, traceable citations, governance controls, FastAPI, and repeatable evaluation.

**Status:** CLI, API, sample data, and evaluation paths | **Public release:** 2026-06-10

| Start here | Resource |
|---|---|
| Primary documentation | [Five-minute demo](./docs/FIVE_MINUTE_DEMO.md) |
| Reproducibility / implementation | [Data governance](./docs/DATA_GOVERNANCE.md) |
| Verified outcomes | [Result summary](./FINAL_RESULT_SUMMARY.md) |


---
## Highlights
- LangGraph workflow with routing and evidence composition
- pgvector-backed vector search (Postgres)
- Hybrid retrieval with vector search + keyword merge
- Lightweight reranker for better structure and identifier matching
- OpenAI-compatible chat client with vLLM endpoint aliases (`LLM_PROVIDER=vllm`, `VLLM_BASE_URL`, `VLLM_API_KEY`)
- Optional pgvector vs Milvus retrieval-backend ablation harness
- CLI-first design for easy automation and HPC runs
- FastAPI layer for web backends and database websites
- Clear evaluation entry points (offline + prompt-level)

## Architecture
```mermaid
flowchart TD
  Q[User Query] --> R{Route}
  R -->|Structured| S[CSV Card Retrieval]
  R -->|Docs| D[Methodology Doc Retrieval]
  S --> E[Evidence Compose]
  D --> E
  E --> G[Answer Generator]
  G --> O[Answer + Citations]
```

## Quick Start
```bash
# 1) Start Postgres + pgvector
#   docker compose up -d

# 2) Configure
#   copy .env.example to .env and set DB credentials

# 2.1) API setup (recommended for production-like demo)
#   set OPENAI_API_KEY=...

# 3) Ingest sample data
#   python -m ragkb.cli ingest --input ./data/sample

# 4) Ask
#   python -m ragkb.cli ask --question "What is a knottin?"

# 5) Run lightweight offline eval
#   python -m ragkb.cli eval --config configs/default.yaml
```

### One-Command Demo Bootstrap

For the fastest outsider-friendly demo, use:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_sample_demo.ps1 -StartCompose -RunEval
```

That script ingests the checked-in samples, runs the lightweight eval, and also writes `offline_eval_slice_summary.json`. The matching walkthrough is documented in `docs/FIVE_MINUTE_DEMO.md`.

If you want the lightest possible interview demo path with no local embedding model download, switch to:

```powershell
set EMBEDDING_PROVIDER=local_hash
set ANSWER_MODE=extractive
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_sample_demo.ps1 -StartCompose -RunEval
```

That route is intentionally lower-fidelity than the default `bge_m3 + openai` setup, but it is the fastest way to get a clean first run on a fresh machine.

### Verified Sample Flow
The repo now ships with a checked-in mixed sample set:
- `data/hf_ragppi_sample/ragppi_ingest.csv`
- `data/sample/fbtp_methodology_sample.docx`
- `data/eval_template.jsonl`

For the default project route, use local `bge-m3` embeddings plus OpenAI-compatible generation:
```bash
set EMBEDDING_PROVIDER=bge_m3
set EMBEDDING_MODEL=BAAI/bge-m3
set EMBEDDING_DIM=1024
set LLM_MODEL=gpt-5.4
set ANSWER_MODE=openai
ragkb reset
ragkb ingest --input .\data\hf_ragppi_sample\ragppi_ingest.csv
ragkb ingest --input .\data\sample\fbtp_methodology_sample.docx
python scripts/run_default_eval.py
```

For a local vLLM-compatible serving endpoint, keep the same OpenAI-compatible generation path and switch only the endpoint variables:
```bash
set LLM_PROVIDER=vllm
set VLLM_BASE_URL=http://127.0.0.1:8000/v1
set VLLM_API_KEY=local-key
set LLM_MODEL=minimind
set ANSWER_MODE=openai
```

To run the backend-ablation harness without a Milvus service, use the environment/status smoke first:
```bash
python scripts/run_vector_backend_ablation.py --backend milvus --max-rows 2 --output-dir reports/retrieval_ablation/vector_backend_smoke
```

For a real Milvus comparison, configure `MILVUS_URI` and provide one or more source JSONL files for collection creation:
```bash
set MILVUS_URI=http://127.0.0.1:19530
python scripts/run_vector_backend_ablation.py --backend both --milvus-source-jsonl ..\fbbp-mcp-rag-server\formal_snapshots\fbbp_private_v2026_04\interaction_cards_v2.jsonl --milvus-source-jsonl ..\fbbp-mcp-rag-server\formal_snapshots\fbbp_private_v2026_04\protein_cards_v2.jsonl --milvus-drop-existing
```

## HTTP API
The project now includes a FastAPI service so your website backend can call the same RAG engine over HTTP.

### Start The API
```bash
# after pip install -e .
ragkb-api

# or without installing the console script
python -m uvicorn ragkb.api:app --app-dir src --host 0.0.0.0 --port 8000
```

### API Environment
```bash
RAGKB_API_HOST=0.0.0.0
RAGKB_API_PORT=8000
RAGKB_API_CORS_ORIGINS=http://localhost:3000,http://localhost:5173
RAGKB_ALLOW_LOCAL_PATH_INGEST=0
RAGKB_API_TOKEN=change-me
```

- `RAGKB_API_CORS_ORIGINS` controls which frontend origins can call the API.
- `RAGKB_ALLOW_LOCAL_PATH_INGEST=1` enables `POST /ingest/path` for trusted internal/admin use only.
- `RAGKB_API_TOKEN` enables Bearer auth for protected endpoints.
- For browser uploads, use `POST /ingest/upload` instead of exposing server filesystem paths.

### Main Endpoints
- `GET /health`: service + database status
- `GET /api/v1/health`: authenticated health endpoint for frontend/backend integration
- `GET /sources`: list ingested sources
- `GET /api/v1/sources`: versioned source listing
- `GET /chunks?source=...&chunk_id=...`: fetch one stored chunk
- `GET /api/v1/chunks?source=...&chunk_id=...`: versioned chunk fetch
- `POST /query`: retrieve or answer a question
- `POST /api/v1/query`: versioned query endpoint for frontend use
- `POST /ingest/upload`: upload a `CSV/DOCX/PDF/TXT/MD` file and ingest it
- `POST /api/v1/ingest/upload`: versioned upload ingest
- `POST /ingest/path`: ingest a local server path when explicitly enabled
- `POST /api/v1/ingest/path`: versioned path ingest for trusted backends

Protected endpoints require:
```http
Authorization: Bearer <RAGKB_API_TOKEN>
```

### Query Example
```bash
curl -X POST "http://127.0.0.1:8000/api/v1/query" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer change-me" \
  -d "{\"query\":\"knottin 的典型特征是什么？\",\"top_k\":5,\"engine\":\"langgraph\",\"include_answer\":true,\"include_evidence\":true}"
```

### Frontend Integration Pattern
Recommended deployment shape:
```text
Browser / Database Website
          |
          v
   Your backend API
          |
          v
      ragkb FastAPI
          |
          v
   Postgres + pgvector
```

Do not expose Postgres credentials or model API keys to the browser.

## Local Embedding Mode (Recommended)
- Set `EMBEDDING_PROVIDER=bge_m3` and `EMBEDDING_MODEL=BAAI/bge-m3`.
- The default route uses local `bge-m3` embeddings with OpenAI-compatible generation.
- If you change `EMBEDDING_MODEL` or `EMBEDDING_DIM`, recreate the table or use a new `PGTABLE` name.
- Recommended runtime toggles:
  - `RETRIEVAL_MODE=hybrid`
  - `RERANKER_ENABLED=1`

## API Mode (Recommended)
- Set `OPENAI_API_KEY` plus `OPENAI_BASE_URL` / `OPENAI_API_BASE` in `.env`.
- `ANSWER_MODE=openai` enables LLM answering with citations.
- The checked-in default route pairs local `bge-m3` embeddings with an OpenAI-compatible chat model such as `gpt-5.4`.
- If you need a no-download smoke test, you can still temporarily switch to `EMBEDDING_PROVIDER=local_hash`.
`MIN_SCORE` controls the minimum similarity for answering. Below this, the system refuses to answer.

## Safety & Reliability
- Prompt injection defense: the model only uses retrieved context.
- Refusal on low evidence: answers are blocked when similarity < `MIN_SCORE`.
- Fixed citation format and evidence table for traceability.

## LangGraph Mode (Week 2)
- Default `ask` uses LangGraph routing: `--engine langgraph`.
- You can force direct retrieval by `--engine direct`.

## Commands (CLI)
- `ingest`: parse and index data
- `ask`: retrieve + generate
- `feedback`: store human ratings
- `eval`: run offline evaluation
 - `reset`: drop and recreate vector table
The `ask` output includes an evidence table with structured metadata fields.

## Mixed Retrieval (CSV + Docs)
- Structured queries route to CSV records.
- Methodology/definition questions route to document-like sources (`DOCX`, `PDF`, `TXT`, `Markdown`).

### Structured Filters (CSV)
Use `--filter` to apply field-level filters on CSV metadata. Examples:
```bash
ragkb ask --question "show knottin entries" --filter "Scaffold_Category=knottin"
ragkb ask --question "affinity < 10" --filter "Affinity_Data_value<10"
ragkb ask --question "human target" --filter "Targets_species_name~Homo sapiens"
```
You can also force record type:
```bash
ragkb ask --question "methodology" --record-type doc
```

## Local Dev With Your Data
```bash
# CSV ingest (limit for quick sanity check)
ragkb ingest --input "./data/hf_ragppi_sample/ragppi_ingest.csv" --limit 200

# DOCX ingest (methodology doc)
ragkb ingest --input "./data/sample/fbtp_methodology_sample.docx"

# PDF ingest (provide your own local file)
ragkb ingest --input ".\\data\\sample.pdf"
```

## Incremental Updates
- `ingest` now de-duplicates by `source + chunk_id` and updates existing rows in place.
- You can safely re-run the same ingest command without growing duplicate rows.
- For new data versions, either reset or set a new `PGTABLE` name.

## Retrieval Controls
- `RETRIEVAL_MODE=hybrid|semantic|keyword`
- `HYBRID_VECTOR_WEIGHT` and `HYBRID_KEYWORD_WEIGHT`
- `RERANKER_ENABLED=1|0`
- `RERANKER_TOP_N`

Recommended default:
```bash
set RETRIEVAL_MODE=hybrid
set RERANKER_ENABLED=1
```

## Model & Version
- LLM: `LLM_MODEL` (default `gpt-5.4`)
- Embeddings: `EMBEDDING_MODEL` (default `BAAI/bge-m3`)

## Evaluation (Week 3)
- `ragkb eval --config configs/default.yaml` runs a lightweight offline eval for the main project itself.
- Use `python scripts/run_formal_eval.py --help` and `python scripts/run_extended_eval.py --help` to inspect the larger evaluation entry points.

### Smoke Regression vs Formal Eval Pack

- `data/eval_template.jsonl`: current 25-row smoke regression set used for fast release gating
- The `120` formal and `300` extended packs are generated from full formal-card inputs and are not duplicated in this public repository package.
- The promoted fixed 120-question benchmark release is published in [`llm-eval-benchmark`](https://github.com/changyufei222/llm-eval-benchmark).

Build the formal eval pack:

```powershell
python scripts/build_formal_eval_pack.py
```

Run the larger formal eval:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_formal_eval.ps1
python scripts/build_formal_eval_slice_summary.py
```

Run the wider extended eval:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_extended_eval.ps1
python scripts/build_extended_eval_slice_summary.py
```

The formal eval path intentionally pins a more repeatable offline-friendly runtime:

- `PGHOST=127.0.0.1`
- `RERANKER_ENABLED=0`
- `ANSWER_MODE=extractive`

That keeps the formal pack focused on retrieval grounding instead of depending on a live external answer provider.

### Offline Eval Outputs
- `reports/latest/offline_eval_results.jsonl`
- `reports/latest/offline_eval_results.csv`
- `reports/latest/offline_eval_results.md`
- `reports/latest/offline_eval_summary.md`
- `reports/latest/offline_eval_summary.json`
- `reports/latest/offline_eval_summary.png`
- `reports/latest/offline_eval_slice_summary.json`
- `reports/latest/offline_eval_slice_summary.md`

### Formal Eval Outputs
- `reports/formal_eval/latest/offline_eval_results.jsonl`
- `reports/formal_eval/latest/offline_eval_results.csv`
- `reports/formal_eval/latest/offline_eval_results.md`
- `reports/formal_eval/latest/offline_eval_summary.json`
- `reports/formal_eval/latest/offline_eval_summary.md`
- `reports/formal_eval/latest/offline_eval_summary.png`
- `reports/formal_eval/latest/offline_eval_slice_summary.json`
- `reports/formal_eval/latest/offline_eval_slice_summary.md`

### Extended Eval Outputs
- `reports/extended_eval/latest/offline_eval_results.jsonl`
- `reports/extended_eval/latest/offline_eval_results.csv`
- `reports/extended_eval/latest/offline_eval_results.md`
- `reports/extended_eval/latest/offline_eval_summary.json`
- `reports/extended_eval/latest/offline_eval_summary.md`
- `reports/extended_eval/latest/offline_eval_summary.png`
- `reports/extended_eval/latest/offline_eval_slice_summary.json`
- `reports/extended_eval/latest/offline_eval_slice_summary.md`

### Offline Eval Dataset Schema
Each JSONL row can include:
- `question`: evaluation question
- `record_type`: optional, e.g. `csv`, `doc`, `docx`, or `pdf`
- `filters`: optional list of filters such as `Scaffold_Category=knottin`
- `ground_truth`: optional reference answer for rough character-level F1
- `expected_answer_contains`: optional keyword list for answer hit checks
- `expected_source_contains`: optional keyword list for source hit checks
- `tags`: optional labels for organization

`data/eval_template.jsonl` now ships as a 25-row mixed sample regression set with:
- 12 structured CSV questions from `RAGPPI`
- 13 document-style questions from `data/sample/fbtp_methodology_sample.docx`

Replace it with your domain-specific eval rows when you switch from the sample bundle to your real FBBP corpus.

The full internal packs are generated from the formal FBBP corpus:

- `25` smoke regression rows
- `120` formal eval rows
- `300` extended eval rows

They are derived from formal interaction and protein cards. The canonical checked-in snapshot contract is maintained in [`fbbp-mcp-rag-server/formal_snapshots`](https://github.com/changyufei222/fbbp-mcp-rag-server/tree/main/formal_snapshots).

## Data Sources
- Methodology sample: `data/sample/fbtp_methodology_sample.docx`
- Structured sample: `data/hf_ragppi_sample/ragppi_ingest.csv`

Note: do not commit full datasets. Store scripts + small samples only.

## Data Governance and Release Gate

The FBBP data governance contract is documented in:

- `docs/DATA_GOVERNANCE.md`

Run the final backend release gate with Docker live validation:

```powershell
python scripts\final_release_check.py --require-docker-live
```

CI-style release gate:

- `.github/workflows/fbbp-rag-release-gate.yml`
- `python scripts/build_formal_eval_pack.py`
- `python scripts/build_eval_slice_summary.py`
- `powershell -ExecutionPolicy Bypass -File scripts/run_formal_eval.ps1`
- `python scripts/build_formal_eval_slice_summary.py`
- `powershell -ExecutionPolicy Bypass -File scripts/run_extended_eval.ps1`
- `python scripts/build_extended_eval_slice_summary.py`
- `python scripts/final_release_check.py`

It checks:

- RAG-ready data summary and non-empty JSONL card files
- smoke offline eval artifacts and regression metrics
- formal eval artifacts and pack manifest as blocking release criteria
- extended eval artifacts as non-blocking wider evidence
- Docker Compose syntax
- API auth/CORS/local-path controls
- FBBP public naming

## License
No standalone license file is included in this portfolio release. Add a license file before reusing or redistributing the code outside the repository owner's intended publication context.

## Roadmap
- Add a one-command sample bootstrap script for Windows and WSL.
- Add a stronger learned reranker option on top of the current lightweight reranker.
- Add richer low-confidence refusal reporting.
- Add stricter offline eval slices for structure-heavy and methodology-heavy questions.
## Demo Output (Sample)
```text
$ ragkb ask --question "knottin 的典型特征是什么？" --filter "Scaffold_Category=knottin"

回答（示例）：
Knottin 通常是小分子量、具有高稳定性的小型蛋白支架，常用于展示随机肽或靶向结合用途。

Evidence (Top-K):
| # | Score | Scaffold | Target | Organism | Source | Identifier | Date |
|---|---|---|---|---|---|---|---|
| 1 | 0.812 | knottin | Exendin-4 | Heloderma suspectum | The Trp Cage Motif as a Scaffold for the Display of a Randomized Peptide Library on Bacteriophage T7 | 10.1074/jbc.M610722200 | March 30, 2007 |
| 2 | 0.774 | knottin | Exendin-4 | Heloderma suspectum | The Trp Cage Motif as a Scaffold for the Display of a Randomized Peptide Library on Bacteriophage T7 | 10.1074/jbc.M610722200 | March 30, 2007 |
| 3 | 0.742 | knottin | Exendin-4 | Heloderma suspectum | The Trp Cage Motif as a Scaffold for the Display of a Randomized Peptide Library on Bacteriophage T7 | 10.1074/jbc.M610722200 | March 30, 2007 |
```


