# FBBP Offline Card Retrieval Ablation

| route_mode | variant | samples | route_accuracy | avg_source_hit_rate | avg_chunk_hit_rate | avg_context_count | avg_latency_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| default | bm25 | 10 | 0.3 | 0.3 | 0.0 | 5.0 | 0.663 |
| default | dense | 10 | 0.3 | 0.3 | 0.1 | 5.0 | 0.251 |
| default | hybrid | 10 | 0.3 | 0.3 | 0.1 | 5.0 | 0.822 |
| repaired | bm25 | 10 | 1.0 | 1.0 | 0.2 | 5.0 | 0.418 |
| repaired | dense | 10 | 1.0 | 1.0 | 0.3 | 5.0 | 0.264 |
| repaired | hybrid | 10 | 1.0 | 1.0 | 0.6 | 5.0 | 0.913 |
| oracle | bm25 | 10 | 1.0 | 1.0 | 0.2 | 5.0 | 0.42 |
| oracle | dense | 10 | 1.0 | 1.0 | 0.3 | 5.0 | 0.256 |
| oracle | hybrid | 10 | 1.0 | 1.0 | 0.6 | 5.0 | 0.908 |

## Scope

- Evaluation-side diagnostic over existing `*_cards_v2.jsonl` files.
- Does not read or modify the pgvector index, ingest pipeline, ontology, production retriever, or formal benchmark chain.
- `oracle` route mode fixes the card layer from eval tags; `repaired` mode is a diagnostic interaction-intent control.
