# FBBP Retrieval Ablation Summary

| variant | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_chunk_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 150 | 1.0 | 0.98 | 0.5789 | 0.56 | 0.0881 | 5.0 | 95.4792 | 19.8571 |
| dense | 150 | 0.98 | 0.98 | 0.4978 | 0.48 | 0.168 | 4.9 | 0.7003 | 2168.9327 |
| hybrid | 150 | 0.98 | 0.98 | 0.69 | 0.7 | 0.1234 | 4.9 | 0.4774 | 865.0751 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
