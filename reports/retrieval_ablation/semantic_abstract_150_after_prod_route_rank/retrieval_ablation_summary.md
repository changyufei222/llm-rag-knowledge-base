# FBBP Retrieval Ablation Summary

| variant | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_chunk_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 150 | 1.0 | 0.9867 | 0.4344 | 0.4667 | 0.0773 | 5.0 | 89.1579 | 23.2983 |
| dense | 150 | 0.9867 | 0.9867 | 0.4533 | 0.3933 | 0.1769 | 4.9333 | 0.7037 | 1504.8077 |
| hybrid | 150 | 0.9867 | 0.9867 | 0.6889 | 0.6533 | 0.1498 | 4.9333 | 0.4986 | 956.0345 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
