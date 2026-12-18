# Vector Backend Ablation

- Eval pack: `data/eval_packs/semantic_abstract_eval_pack.jsonl`
- Rows: `2`
- top_k: `5`
- Milvus status: `pymilvus_unavailable:ModuleNotFoundError`

| Backend | Rows | OK Rows | Errors | Chunk Hit Rate | Source Hit Rate | Avg Latency ms |
|---|---:|---:|---:|---:|---:|---:|
| milvus | 2 | 0 | 2 | None | None | 0.0 |
