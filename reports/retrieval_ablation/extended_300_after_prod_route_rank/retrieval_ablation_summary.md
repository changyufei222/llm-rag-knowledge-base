# FBBP Retrieval Ablation Summary

| variant | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_chunk_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 300 | 1.0 | 0.9933 | 0.9933 | None | 0.2467 | 1.0667 | 52.709 | 12.1362 |
| dense | 300 | 0.9933 | 0.9933 | 0.9933 | None | 0.2502 | 0.9933 | 0.6957 | 1284.6559 |
| hybrid | 300 | 0.9933 | 0.9933 | 0.9933 | None | 0.2502 | 0.9933 | 0.6871 | 527.7591 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
