# FBBP Offline Card Retrieval Ablation

| route_mode | variant | samples | route_accuracy | avg_source_hit_rate | avg_chunk_hit_rate | avg_context_count | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default | bm25 | 150 | 0.34 | 0.34 | 0.1867 | 5.0 | 0.4021 |
| default | dense | 150 | 0.34 | 0.34 | 0.1933 | 5.0 | 0.2798 |
| default | hybrid | 150 | 0.34 | 0.34 | 0.2067 | 5.0 | 0.8668 |
| repaired | bm25 | 150 | 0.9933 | 0.9933 | 0.7467 | 5.0 | 0.3933 |
| repaired | dense | 150 | 0.9933 | 0.9933 | 0.8133 | 5.0 | 0.2777 |
| repaired | hybrid | 150 | 0.9933 | 0.9933 | 0.86 | 5.0 | 0.8727 |
| oracle | bm25 | 150 | 1.0 | 1.0 | 0.7533 | 5.0 | 0.4091 |
| oracle | dense | 150 | 1.0 | 1.0 | 0.82 | 5.0 | 0.2879 |
| oracle | hybrid | 150 | 1.0 | 1.0 | 0.8667 | 5.0 | 0.9123 |

## Scope

- Evaluation-side diagnostic over existing `*_cards_v2.jsonl` files.
- Does not read or modify the pgvector index, ingest pipeline, ontology, production retriever, or formal benchmark chain.
- `oracle` route mode fixes the card layer from eval tags; `repaired` mode is a diagnostic interaction-intent control.
