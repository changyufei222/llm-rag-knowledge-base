# FBBP Retrieval Ablation Summary

| variant | samples | answer_rate | avg_source_hit_rate | avg_answer_keyword_hit_rate | avg_chunk_hit_rate | avg_gt_char_f1 | avg_context_count | avg_top_score | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bm25 | 150 | 1.0 | 0.9867 | 0.4344 | 0.4667 | 0.0773 | 5.0 | 89.1579 | 24.3145 |
| dense | 150 | 0.9533 | 0.5867 | 0.42 | 0.24 | 0.1671 | 4.7667 | 0.6885 | 1511.2219 |
| hybrid | 150 | 0.9533 | 0.5867 | 0.4555 | 0.2467 | 0.1662 | 4.7667 | 0.4889 | 920.6739 |

## Notes

- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.
- `dense` uses the existing pgvector semantic retriever with reranking disabled.
- `keyword` uses the existing exact/substring keyword retrieval path.
- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.
- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.
