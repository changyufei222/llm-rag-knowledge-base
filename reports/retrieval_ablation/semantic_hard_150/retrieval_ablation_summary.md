# FBBP Retrieval Ablation Summary

| variant | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_chunk_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 150 | 1.0 | 0.98 | 0.67 | 0.7267 | 0.1051 | 5.0 | 105.6753 | 23.7338 |
| dense | 150 | 0.8333 | 0.32 | 0.6489 | 0.1733 | 0.197 | 4.1133 | 0.727 | 1386.5279 |
| keyword | 150 | 0.8333 | 0.32 | 0.6733 | 0.1533 | 0.1999 | 2.8733 | 0.7622 | 770.4225 |
| hybrid | 150 | 0.8333 | 0.32 | 0.6844 | 0.1733 | 0.1971 | 4.1133 | 0.6455 | 770.0703 |
| hybrid_rerank | 150 | 0.8333 | 0.32 | 0.7089 | 0.18 | 0.1958 | 4.1133 | 0.6343 | 7324.4305 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
