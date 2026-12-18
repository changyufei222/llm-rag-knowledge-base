# FBBP Retrieval Ablation Summary

| variant | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 300 | 1.0 | 0.9933 | 0.9933 | 0.2467 | 1.0667 | 52.709 | 8.4606 |
| dense | 300 | 0.9933 | 0.9933 | 0.9933 | 0.2502 | 0.9933 | 0.6957 | 753.3341 |
| keyword | 300 | 0.9933 | 0.9933 | 0.9933 | 0.2502 | 0.9933 | 0.8075 | 450.128 |
| hybrid | 300 | 0.9933 | 0.9933 | 0.9933 | 0.2502 | 0.9933 | 0.6871 | 455.6781 |
| hybrid_rerank | 300 | 0.9933 | 0.9933 | 0.9933 | 0.2502 | 0.9933 | 0.6871 | 1485.8283 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
