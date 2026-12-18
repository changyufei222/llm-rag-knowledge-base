# Vector Backend Ablation

- Eval pack: `data/eval_packs/semantic_abstract_eval_pack.jsonl`
- Rows: `150`
- top_k: `5`
- Milvus status: `{'ok': True, 'created': True, 'record_count': 3992, 'mode': 'milvus_lite'}`

| Backend | Rows | OK Rows | Errors | Chunk Hit Rate | Source Hit Rate | Avg Latency ms |
|---|---:|---:|---:|---:|---:|---:|
| pgvector | 150 | 150 | 0 | 0.18 | 0.82 | 49.43 |
| milvus | 150 | 150 | 0 | 0.04 | 1.0 | 1123.83 |
