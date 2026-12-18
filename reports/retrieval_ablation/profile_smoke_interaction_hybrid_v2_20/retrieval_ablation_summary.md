# FBBP Retrieval Ablation Summary

| variant | retrieval_profile | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_chunk_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | interaction_hybrid_v2 | 20 | 1.0 | 1.0 | 0.3 | 0.25 | 0.0814 | 5.0 | 105.799 | 30.6085 |
| dense | interaction_hybrid_v2 | 20 | 1.0 | 1.0 | 0.3833 | 0.3 | 0.2201 | 5.0 | 0.7084 | 24518.669 |
| hybrid | interaction_hybrid_v2 | 20 | 1.0 | 1.0 | 0.6833 | 0.7 | 0.1702 | 5.0 | 0.499 | 1632.65 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
- `retrieval_profile=baseline_v1` preserves the frozen benchmark retriever behavior.
- `retrieval_profile=interaction_hybrid_v2` enables guarded interaction routing and within-layer hybrid ranking.
