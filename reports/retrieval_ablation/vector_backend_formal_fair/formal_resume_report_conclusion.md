# pgvector vs Milvus Formal Backend Ablation

## Conclusion Scope

This run is a formal backend-engineering ablation for resume/report use. It compares pgvector and Milvus under the same source corpus, embedding provider, eval pack, and top-k setting.

Do not present this as a final semantic model-quality benchmark. The embedding provider in this run is `local_hash`, so the conclusion is about backend integration, retrieval pipeline parity, and measured latency/hit behavior under a controlled local setup.

## Environment Variables

| Variable | Value | Status | Evidence |
|---|---|---|---|
| `FBBP_A2A_REDIS_URL` | `redis://127.0.0.1:6379/0` | Verified live | Redis-compatible Memurai service is running on local port 6379; Redis queue probe succeeded with `task_probe_redis_queue`. |
| `FBBP_A2A_POSTGRES_DSN` | `postgresql://ragkb:ragkb@localhost:5432/ragkb?connect_timeout=5` | Verified live | WSL PostgreSQL/pgvector is reachable from Windows localhost; Postgres queue probe succeeded with `task_probe_postgres_queue`. |
| `MILVUS_URI` | `<local_repo_path>/reports/retrieval_ablation/vector_backend_formal_fair/milvus_lite.db` | Verified for ablation | Milvus Lite index was created and populated with 3992 records. |
| `VLLM_BASE_URL` | `http://127.0.0.1:8000/v1` | Adapter-ready, not live | Use this value after starting a local OpenAI-compatible vLLM server. vLLM is not currently installed/running on this machine. |

## Fairness Controls

| Control | Value |
|---|---|
| Source corpus | `interaction_cards_v2.jsonl` + `protein_cards_v2.jsonl` |
| Indexed records per backend | 3992 |
| Eval pack | `data/eval_packs/semantic_abstract_eval_pack.jsonl` |
| Evaluated rows | 150 |
| top_k | 5 |
| Embedding provider | `local_hash` |
| pgvector table | `fbbp_vector_backend_ablation_local_hash` |
| Milvus mode | `milvus_lite` |

## Formal Result Table

| Backend | Rows | OK Rows | Errors | Chunk Hit Rate | Source Hit Rate | Avg Latency ms |
|---|---:|---:|---:|---:|---:|---:|
| pgvector | 150 | 150 | 0 | 0.18 | 0.82 | 49.43 |
| Milvus | 150 | 150 | 0 | 0.04 | 1.00 | 1123.83 |

## Resume-Safe Wording

Designed and evaluated a switchable pgvector/Milvus retrieval backend for an Agent/RAG control plane, including controlled corpus rebuild, shared embedding configuration, eval-pack driven retrieval ablation, and reproducible backend comparison reports.

Implemented Redis/Postgres switchable asynchronous queue backends for Agent Control Plane task scheduling, run-state persistence, and failure recovery.

Prepared an OpenAI-compatible/vLLM inference adapter for later local model serving and latency evaluation; local vLLM deployment is reserved for follow-up benchmarking.
