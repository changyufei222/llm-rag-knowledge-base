# FBBP Retrieval Ablation Summary

| variant | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 2 | 1.0 | 0.0 | 0.0 | 0.121 | 5.0 | 26.4198 | 19.69 |
| dense | 2 | 1.0 | 1.0 | 1.0 | 0.2819 | 1.0 | 0.7015 | 2398.82 |
| hybrid | 2 | 1.0 | 1.0 | 1.0 | 0.2819 | 1.0 | 0.8059 | 422.69 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
