# FBBP Retrieval Ablation Summary

| variant | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_chunk_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 120 | 1.0 | 1.0 | 1.0 | None | 0.2459 | 1.0333 | 53.8741 | 13.3317 |
| dense | 120 | 1.0 | 1.0 | 1.0 | None | 0.2459 | 1.0 | 0.7018 | 1720.4103 |
| hybrid | 120 | 1.0 | 1.0 | 1.0 | None | 0.2459 | 1.0 | 0.6895 | 1224.7779 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
