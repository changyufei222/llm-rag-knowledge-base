# Retrieval Ablation Bootstrap CI

- Source details: `reports\retrieval_ablation\semantic_abstract_150_after_prod_route_rank\retrieval_ablation_details.jsonl`
- Iterations: `10000`
- Seed: `20260519`

## Variant Means

| variant | metric | observed | bootstrap mean | 95% CI | samples |
|---|---|---:|---:|---:|---:|
| bm25 | answer_found | 1.0 | 1.0 | [1.0, 1.0] | 150 |
| bm25 | source_hit_rate | 0.9867 | 0.9866 | [0.9667, 1.0] | 150 |
| bm25 | answer_keyword_hit_rate | 0.4344 | 0.4351 | [0.3667, 0.5044] | 150 |
| bm25 | chunk_hit_rate | 0.4667 | 0.4665 | [0.3867, 0.5467] | 150 |
| dense | answer_found | 0.9867 | 0.9866 | [0.9667, 1.0] | 150 |
| dense | source_hit_rate | 0.9867 | 0.9866 | [0.9667, 1.0] | 150 |
| dense | answer_keyword_hit_rate | 0.4533 | 0.454 | [0.3978, 0.5089] | 150 |
| dense | chunk_hit_rate | 0.3933 | 0.3932 | [0.3133, 0.4733] | 150 |
| hybrid | answer_found | 0.9867 | 0.9869 | [0.9667, 1.0] | 150 |
| hybrid | source_hit_rate | 0.9867 | 0.9867 | [0.9667, 1.0] | 150 |
| hybrid | answer_keyword_hit_rate | 0.6889 | 0.6889 | [0.6367, 0.74] | 150 |
| hybrid | chunk_hit_rate | 0.6533 | 0.6539 | [0.58, 0.7333] | 150 |

## Paired Differences

| comparison | metric | observed diff | bootstrap mean diff | 95% CI | P(diff > 0) | samples |
|---|---|---:|---:|---:|---:|---:|
| hybrid - bm25 | answer_found | -0.0133 | -0.0135 | [-0.0333, 0.0] | 0.0 | 150 |
| hybrid - bm25 | source_hit_rate | 0.0 | 0.0 | [0.0, 0.0] | 0.0 | 150 |
| hybrid - bm25 | answer_keyword_hit_rate | 0.2544 | 0.2541 | [0.1822, 0.3267] | 1.0 | 150 |
| hybrid - bm25 | chunk_hit_rate | 0.1867 | 0.1867 | [0.08, 0.2867] | 0.9998 | 150 |
| hybrid - dense | answer_found | 0.0 | 0.0 | [0.0, 0.0] | 0.0 | 150 |
| hybrid - dense | source_hit_rate | 0.0 | 0.0 | [0.0, 0.0] | 0.0 | 150 |
| hybrid - dense | answer_keyword_hit_rate | 0.2356 | 0.2357 | [0.1778, 0.2956] | 1.0 | 150 |
| hybrid - dense | chunk_hit_rate | 0.26 | 0.2605 | [0.1867, 0.3333] | 1.0 | 150 |
