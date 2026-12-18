# Retrieval Ablation Bootstrap CI

- Source details: `reports\retrieval_ablation\semantic_abstract_blind_holdout_150_after_prod_route_rank\retrieval_ablation_details.jsonl`
- Iterations: `10000`
- Seed: `20260519`

## Variant Means

| variant | metric | observed | bootstrap mean | 95% CI | samples |
|---|---|---:|---:|---:|---:|
| bm25 | answer_found | 1.0 | 1.0 | [1.0, 1.0] | 150 |
| bm25 | source_hit_rate | 0.98 | 0.9799 | [0.9533, 1.0] | 150 |
| bm25 | answer_keyword_hit_rate | 0.5789 | 0.5795 | [0.5144, 0.6433] | 150 |
| bm25 | chunk_hit_rate | 0.56 | 0.56 | [0.48, 0.64] | 150 |
| dense | answer_found | 0.98 | 0.9798 | [0.9533, 1.0] | 150 |
| dense | source_hit_rate | 0.98 | 0.9799 | [0.9533, 1.0] | 150 |
| dense | answer_keyword_hit_rate | 0.4978 | 0.4973 | [0.4433, 0.5522] | 150 |
| dense | chunk_hit_rate | 0.48 | 0.4802 | [0.4, 0.56] | 150 |
| hybrid | answer_found | 0.98 | 0.98 | [0.9533, 1.0] | 150 |
| hybrid | source_hit_rate | 0.98 | 0.98 | [0.9533, 1.0] | 150 |
| hybrid | answer_keyword_hit_rate | 0.69 | 0.69 | [0.6278, 0.7489] | 150 |
| hybrid | chunk_hit_rate | 0.7 | 0.7005 | [0.6267, 0.7733] | 150 |

## Paired Differences

| comparison | metric | observed diff | bootstrap mean diff | 95% CI | P(diff > 0) | samples |
|---|---|---:|---:|---:|---:|---:|
| hybrid - bm25 | answer_found | -0.02 | -0.02 | [-0.0467, 0.0] | 0.0 | 150 |
| hybrid - bm25 | source_hit_rate | 0.0 | 0.0 | [0.0, 0.0] | 0.0 | 150 |
| hybrid - bm25 | answer_keyword_hit_rate | 0.1111 | 0.1114 | [0.0422, 0.1822] | 0.9992 | 150 |
| hybrid - bm25 | chunk_hit_rate | 0.14 | 0.1401 | [0.04, 0.24] | 0.9955 | 150 |
| hybrid - dense | answer_found | 0.0 | 0.0 | [0.0, 0.0] | 0.0 | 150 |
| hybrid - dense | source_hit_rate | 0.0 | 0.0 | [0.0, 0.0] | 0.0 | 150 |
| hybrid - dense | answer_keyword_hit_rate | 0.1922 | 0.1922 | [0.1311, 0.2545] | 1.0 | 150 |
| hybrid - dense | chunk_hit_rate | 0.22 | 0.2197 | [0.1467, 0.2933] | 1.0 | 150 |
