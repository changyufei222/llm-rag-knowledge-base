# FBBP Offline Card Retrieval Ablation

| route_mode | variant | samples | route_accuracy | avg_source_hit_rate | avg_chunk_hit_rate | avg_context_count | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default | bm25 | 150 | 0.6 | 0.6 | 0.34 | 5.0 | 0.4081 |
| default | dense | 150 | 0.6 | 0.6 | 0.24 | 5.0 | 0.2832 |
| default | hybrid | 150 | 0.6 | 0.6 | 0.4333 | 5.0 | 0.8847 |
| repaired | bm25 | 150 | 0.9867 | 0.9867 | 0.52 | 5.0 | 0.4233 |
| repaired | dense | 150 | 0.9867 | 0.9867 | 0.3867 | 5.0 | 0.302 |
| repaired | hybrid | 150 | 0.9867 | 0.9867 | 0.7267 | 5.0 | 0.9417 |
| oracle | bm25 | 150 | 1.0 | 1.0 | 0.5333 | 5.0 | 0.4261 |
| oracle | dense | 150 | 1.0 | 1.0 | 0.3933 | 5.0 | 0.3139 |
| oracle | hybrid | 150 | 1.0 | 1.0 | 0.7333 | 5.0 | 0.9851 |

## Scope

- Evaluation-side diagnostic over existing `*_cards_v2.jsonl` files.
- Does not read or modify the pgvector index, ingest pipeline, ontology, production retriever, or formal benchmark chain.
- `oracle` route mode fixes the card layer from eval tags; `repaired` mode is a diagnostic interaction-intent control.
