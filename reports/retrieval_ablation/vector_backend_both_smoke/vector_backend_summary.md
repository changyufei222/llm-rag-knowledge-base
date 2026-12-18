# Vector Backend Ablation

- Eval pack: `data/eval_packs/semantic_abstract_eval_pack.jsonl`
- Rows: `2`
- top_k: `5`
- Milvus status: `{'ok': True, 'created': False, 'record_count': 3992, 'mode': 'milvus_lite'}`

| Backend | Rows | OK Rows | Errors | Chunk Hit Rate | Source Hit Rate | Avg Latency ms |
|---|---:|---:|---:|---:|---:|---:|
| pgvector | 2 | 1 | 1 | 0.0 | 1.0 | 27965.91 |
| milvus | 2 | 0 | 2 | None | None | 2.24 |
