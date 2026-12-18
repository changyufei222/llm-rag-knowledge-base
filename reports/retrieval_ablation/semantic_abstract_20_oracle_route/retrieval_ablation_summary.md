# FBBP Retrieval Ablation Summary

| variant | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_chunk_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 20 | 1.0 | 1.0 | 0.3 | 0.25 | 0.0814 | 5.0 | 105.799 | 25.12 |
| dense | 20 | 1.0 | 1.0 | 0.3833 | 0.3 | 0.2201 | 5.0 | 0.7084 | 10571.591 |
| hybrid | 20 | 1.0 | 1.0 | 0.3833 | 0.3 | 0.2201 | 5.0 | 0.513 | 521.256 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
