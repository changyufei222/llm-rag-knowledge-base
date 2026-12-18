# FBBP Semantic Retrieval Diagnostic Report

## Scope

This report is evaluation-side only. It does not modify the FBBP RAG retriever, pgvector index, ingest pipeline, ontology, or formal benchmark chain.

The current diagnostic line separates three different questions:

| Layer | Dataset | Purpose | Current status |
|---|---|---|---|
| Formal release gate | `data/eval_packs/formal_eval_pack.jsonl` | Fixed structured source-hit sanity check | Completed, 120 rows |
| Extended release gate | `data/eval_packs/extended_eval_pack.jsonl` | Larger fixed structured source-hit sanity check | Completed, 300 rows |
| Route-stress diagnostic | `data/eval_packs/semantic_hard_eval_pack.jsonl` | Tests whether dense/hybrid route interaction questions into the intended card layer | Completed, 150 rows |
| Semantic-abstract diagnostic | `data/eval_packs/semantic_abstract_eval_pack.jsonl` | Reduces direct ID/name leakage for a fairer paraphrase/hard-negative test | Built and audited, run blocked by current DB connectivity |

## Existing Formal Results

The corrected formal and extended ablations show that the existing 120/300 eval packs are dominated by structured entity/card lookup rather than semantic paraphrase.

| Dataset | bm25 source hit | dense source hit | hybrid source hit | main interpretation |
|---|---:|---:|---:|---|
| formal 120 | 1.0000 | 1.0000 | 1.0000 | All methods recover fixed structured sources after applying the same card-layer constraints |
| extended 300 | 0.9933 | 0.9933 | 0.9933 | Same conclusion at larger size |

Safe conclusion:

> On the frozen formal and extended eval packs, BM25 is fastest and matches dense/hybrid on aggregate hit metrics. These packs are valid release gates, but they do not prove semantic retrieval superiority.

## Route-Stress Result

Dataset: `data/eval_packs/semantic_hard_eval_pack.jsonl`

Output: `reports/retrieval_ablation/semantic_hard_150`

| variant | samples | source hit | answer keyword hit | chunk hit | latency ms |
|---|---:|---:|---:|---:|---:|
| bm25 | 150 | 0.9800 | 0.6700 | 0.7267 | 23.73 |
| dense | 150 | 0.3200 | 0.6489 | 0.1733 | 1386.53 |
| keyword | 150 | 0.3200 | 0.6733 | 0.1533 | 770.42 |
| hybrid | 150 | 0.3200 | 0.6844 | 0.1733 | 770.07 |
| hybrid_rerank | 150 | 0.3200 | 0.7089 | 0.1800 | 7324.43 |

The failure pattern is route-dominant:

| variant | top-1 interaction-card rows | top-1 protein-card rows | chunk-hit rows |
|---|---:|---:|---:|
| bm25 | 100 | 47 | 109 |
| dense | 1 | 124 | 26 |
| keyword | 1 | 124 | 23 |
| hybrid | 1 | 124 | 26 |
| hybrid_rerank | 1 | 124 | 27 |

Interpretation:

- Dense/hybrid mostly return `protein_cards_v2.jsonl` even when the expected answer is an `interaction_cards_v2.jsonl` row.
- This supports a route-classifier/card-layer diagnosis: interaction-centered intent is not reliably preserved for paraphrased interaction-evidence questions.
- It does not prove that dense semantic ranking is intrinsically worse than BM25, because the compared methods are not yet constrained to the same card layer in this completed run.
- It also does not prove BM25 semantic superiority, because this route-stress pack still contains direct lexical hints such as source descriptions and domain names.

## Semantic-Abstract Pack Audit

New dataset: `data/eval_packs/semantic_abstract_eval_pack.jsonl`

Builder: `scripts/build_semantic_hard_eval_pack.py --style semantic_abstract`

Audit manifest:

| property | value |
|---|---:|
| samples | 150 |
| interaction rows | 100 |
| protein rows | 50 |
| explicit `INT/PROT/TBP/STR/CMC` IDs in question | 0 |
| duplicate question groups | 0 |

This pack is intended for the next fairer comparison:

- default routing: measures production-like behavior without modifying retriever internals.
- oracle route from tags: fixes the card layer using gold eval tags, then compares BM25/dense/keyword/hybrid/hybrid-rerank ranking inside the same intended card layer.

This is still evaluation-side only. The oracle route is a diagnostic control, not a production behavior change.

## Route Classifier Diagnostic

Because the existing pgvector/Postgres index is currently unreachable, a DB-free route-classifier diagnostic was added:

```powershell
python scripts\diagnose_route_classifier.py --dataset data\eval_packs\semantic_abstract_eval_pack.jsonl --output-dir reports\retrieval_ablation\route_classifier_semantic_abstract_150
```

This script only loads the eval pack and the local embedding model used by the existing route classifier. It does not access the FBBP index, rebuild data, or change production retrieval code.

Route classifier results:

| dataset | samples | overall accuracy | interaction accuracy | protein accuracy | main error |
|---|---:|---:|---:|---:|---|
| `semantic_hard_eval_pack.jsonl` | 150 | 0.34 | 0.01 | 1.00 | 99/100 interaction rows predicted as protein-centered |
| `semantic_abstract_eval_pack.jsonl` | 150 | 0.60 | 0.40 | 1.00 | 60/100 interaction rows predicted as protein-centered |

Outputs:

- `reports/retrieval_ablation/route_classifier_semantic_hard_150/route_classifier_summary.md`
- `reports/retrieval_ablation/route_classifier_semantic_abstract_150/route_classifier_summary.md`
- corresponding `route_classifier_details.jsonl` and `.csv` files

Interpretation:

- The previous retrieval result was not just an artifact of answer scoring. The route classifier itself strongly favors `protein-centered` for many paraphrased interaction-evidence questions.
- The semantic-abstract rewrite reduces lexical leakage and improves interaction routing from 1% to 40%, but the remaining 60% misroute rate is still too high for a fair dense/hybrid ranking conclusion.
- Therefore, dense/hybrid failures on these semantic interaction tasks should be described as route-classifier/card-layer failures unless an oracle-route retrieval run later shows a separate within-layer ranking problem.

## Evaluation-Side Route Repair Control

An evaluation-only repair control was added to `scripts/diagnose_route_classifier.py`:

```powershell
python scripts\diagnose_route_classifier.py --dataset data\eval_packs\semantic_abstract_eval_pack.jsonl --output-dir reports\retrieval_ablation\route_classifier_semantic_abstract_150_repaired --repair-interaction-intent
```

This does not change production RAG routing. It simulates a stronger interaction-intent layer using explicit phrases such as `interaction evidence`, `interaction-centered`, `binder-target`, `blocking-activity`, `inhibitory status`, and affinity/target wording.

Default vs repaired route-classifier results:

| dataset | mode | overall accuracy | interaction accuracy | protein accuracy | main change |
|---|---|---:|---:|---:|---|
| `semantic_hard_eval_pack.jsonl` | default | 0.34 | 0.01 | 1.00 | interaction rows mostly misrouted to protein |
| `semantic_hard_eval_pack.jsonl` | repaired control | 0.9933 | 1.00 | 0.98 | 100/100 interaction rows routed correctly |
| `semantic_abstract_eval_pack.jsonl` | default | 0.60 | 0.40 | 1.00 | 60/100 interaction rows still misrouted |
| `semantic_abstract_eval_pack.jsonl` | repaired control | 0.9867 | 1.00 | 0.96 | 100/100 interaction rows routed correctly |

Residual risk:

- The repaired control over-routes a small number of protein-centered rows to interaction-centered: 1 row on `semantic_hard`, 2 rows on `semantic_abstract`.
- Those false positives are caused by protein questions containing affinity/blocking language, so this should be treated as a design signal for a production route repair, not as a finished production rule.

Diagnostic conclusion:

> The route-repair control strongly supports the hypothesis that semantic/paraphrase interaction failures are dominated by interaction-intent/card-layer routing. A small targeted route-intent layer is likely to recover the correct candidate space before dense/hybrid ranking. Production adoption still requires a guarded implementation and a live pgvector rerun, but the evaluation-side route/ranking diagnosis is now covered by the offline card-corpus ablation below.

## Offline Card-Corpus Retrieval Ablation

Because the pgvector service remains unavailable in this session, an additional evaluation-side offline ablation was added:

```powershell
python scripts\run_offline_card_retrieval_ablation.py --dataset data\eval_packs\semantic_abstract_eval_pack.jsonl --output-dir reports\retrieval_ablation\offline_card_semantic_abstract_150 --variants bm25 dense hybrid --route-modes default repaired oracle
```

This ablation reads only the existing card JSONL files:

- `data/schema_tables_rag_ready/interaction_cards_v2.jsonl`
- `data/schema_tables_rag_ready/protein_cards_v2.jsonl`

It does not read or modify the pgvector index, ingest pipeline, ontology, production retriever, or formal benchmark chain. It is a diagnostic substitute for isolating route vs ranking behavior while the DB-backed run is blocked.

### Semantic-abstract 150

Output: `reports/retrieval_ablation/offline_card_semantic_abstract_150`

| route mode | variant | route accuracy | source hit | chunk hit |
|---|---|---:|---:|---:|
| default | bm25 | 0.6000 | 0.6000 | 0.3400 |
| default | dense | 0.6000 | 0.6000 | 0.2400 |
| default | hybrid | 0.6000 | 0.6000 | 0.4333 |
| repaired | bm25 | 0.9867 | 0.9867 | 0.5200 |
| repaired | dense | 0.9867 | 0.9867 | 0.3867 |
| repaired | hybrid | 0.9867 | 0.9867 | 0.7267 |
| oracle | bm25 | 1.0000 | 1.0000 | 0.5333 |
| oracle | dense | 1.0000 | 1.0000 | 0.3933 |
| oracle | hybrid | 1.0000 | 1.0000 | 0.7333 |

### Semantic-hard 150

Output: `reports/retrieval_ablation/offline_card_semantic_hard_150`

| route mode | variant | route accuracy | source hit | chunk hit |
|---|---|---:|---:|---:|
| default | bm25 | 0.3400 | 0.3400 | 0.1867 |
| default | dense | 0.3400 | 0.3400 | 0.1933 |
| default | hybrid | 0.3400 | 0.3400 | 0.2067 |
| repaired | bm25 | 0.9933 | 0.9933 | 0.7467 |
| repaired | dense | 0.9933 | 0.9933 | 0.8133 |
| repaired | hybrid | 0.9933 | 0.9933 | 0.8600 |
| oracle | bm25 | 1.0000 | 1.0000 | 0.7533 |
| oracle | dense | 1.0000 | 1.0000 | 0.8200 |
| oracle | hybrid | 1.0000 | 1.0000 | 0.8667 |

Interpretation:

- Default route mode is capped by route accuracy: source hit tracks route accuracy almost exactly.
- Repaired and oracle modes recover source hit to approximately 1.0, proving the main failure layer is card-layer routing.
- Once the card layer is fixed, hybrid gives the best chunk-level retrieval on both semantic-hard and semantic-abstract packs.
- On semantic-abstract, hybrid improves over both BM25 and dense under oracle routing: 0.7333 chunk hit vs 0.5333 BM25 and 0.3933 dense.
- On semantic-hard, hybrid also leads under oracle routing: 0.8667 chunk hit vs 0.7533 BM25 and 0.8200 dense.

Boundary:

- This is a fair evaluation-side route/ranking diagnostic over the frozen v2 card corpus.
- It is not a direct pgvector-index performance measurement.
- It is enough to support an algorithm-report claim that route repair plus hybrid retrieval is the strongest diagnostic configuration on these semantic/paraphrase card tasks.
- It is not enough to claim production pgvector hybrid retrieval has been fixed, because production route logic and the running index were not modified.

## Live Pgvector Semantic-abstract Ablation

The existing live FBBP pgvector index became reachable from WSL with:

- `PGHOST=127.0.0.1`
- `PGTABLE=rag_documents_bge_m3`
- indexed rows: `90680`

No re-ingest or index rebuild was performed.

Live commands were run from WSL against the existing index:

```powershell
wsl -e sh -lc "cd <local_repo_path> && PYTHONPATH=src PGHOST=127.0.0.1 PGPASSWORD=ragkb EMBEDDING_MODEL=<local_path_removed>/models/bge-m3-local RERANKER_MODEL=<local_path_removed>/models/bge-reranker-v2-m3 .venv_wsl_rag/bin/python scripts/run_retrieval_ablation.py --dataset data/eval_packs/semantic_abstract_eval_pack.jsonl --output-dir reports/retrieval_ablation/semantic_abstract_150_oracle_route --variants bm25 dense hybrid --row-retries 5 --oracle-route-from-tags"
```

Live results:

| route mode | variant | source hit | chunk hit | answer rate | latency ms |
|---|---|---:|---:|---:|---:|
| default | bm25 | 0.9867 | 0.4667 | 1.0000 | 24.31 |
| default | dense | 0.5867 | 0.2400 | 0.9533 | 1511.22 |
| default | hybrid | 0.5867 | 0.2467 | 0.9533 | 920.67 |
| repaired | bm25 | 0.9733 | 0.4533 | 1.0000 | 24.57 |
| repaired | dense | 0.9733 | 0.3867 | 0.9867 | 1206.14 |
| repaired | hybrid | 0.9733 | 0.4133 | 0.9867 | 675.18 |
| oracle | bm25 | 0.9867 | 0.4667 | 1.0000 | 23.48 |
| oracle | dense | 0.9867 | 0.3933 | 0.9867 | 1097.62 |
| oracle | hybrid | 0.9867 | 0.4200 | 0.9867 | 483.38 |

Pre-patch live interpretation:

- Default dense/hybrid is route-limited: source hit is only 0.5867.
- Repaired/oracle route controls recover dense/hybrid source hit to about 0.97-0.99 on the real index, so the routing bottleneck is real.
- Before the production patch, after route is fixed, hybrid is better than dense on chunk hit and latency, but it does not beat BM25 on this live semantic-abstract set.
- Before the production patch, BM25 remains the strongest live chunk-hit baseline here: 0.4667 under default/oracle, with much lower latency.
- Therefore the pre-patch real pgvector conclusion was more conservative than the offline card-corpus result: route repair helped dense/hybrid recover candidate layer, but live hybrid ranking still needed within-layer optimization.

Pre-patch algorithm-facing live claim:

> On the existing 90,680-row FBBP pgvector index, the pre-patch semantic-abstract run exposed a dense/hybrid route bottleneck: default dense/hybrid source hit was 0.5867, while repaired/oracle routing restored it to approximately 0.97-0.99. However, before the production ranking patch, BM25 still had the highest chunk hit on this set, and hybrid only improved over dense. This identified the next real optimization target: not only interaction routing but also within-layer ranking for the live index.

## Production Route and Ranking Patch

Production retrieval was then updated without changing the database, index, ingest pipeline, ontology, or formal benchmark data:

- Added a guarded interaction-intent route override in `src/ragkb/retrieval/retriever.py`.
- Added a lightweight within-layer lexical-overlap priority in hybrid merging.
- Increased the per-route candidate pool to at least 20 before final top-k selection.

Guarding rule:

- Strong interaction phrasing such as `interaction evidence`, `interaction-centered`, `binder-target`, `target case`, `blocking-activity`, and `inhibitory status` can force `interaction_card_v2`.
- Ambiguous `affinity` wording alone does not force interaction routing unless paired with `evidence`, `target`, or `interaction`.

### Live semantic-abstract after patch

Output: `reports/retrieval_ablation/semantic_abstract_150_after_prod_route_rank`

| variant | source hit | answer keyword hit | chunk hit | latency ms |
|---|---:|---:|---:|---:|
| bm25 | 0.9867 | 0.4344 | 0.4667 | 23.30 |
| dense | 0.9867 | 0.4533 | 0.3933 | 1504.81 |
| hybrid | 0.9867 | 0.6889 | 0.6533 | 956.03 |

Improvement vs pre-patch default:

| variant | source hit before | source hit after | chunk hit before | chunk hit after |
|---|---:|---:|---:|---:|
| dense | 0.5867 | 0.9867 | 0.2400 | 0.3933 |
| hybrid | 0.5867 | 0.9867 | 0.2467 | 0.6533 |

Regression checks:

| dataset | bm25 source hit | dense source hit | hybrid source hit |
|---|---:|---:|---:|
| `formal_eval_pack.jsonl` | 1.0000 | 1.0000 | 1.0000 |
| `extended_eval_pack.jsonl` | 0.9933 | 0.9933 | 0.9933 |

Updated live conclusion:

> The production route/ranking patch fixes the main live failure mode. On semantic-abstract queries, dense/hybrid source hit recovers from 0.5867 to 0.9867, and hybrid chunk hit improves from 0.2467 to 0.6533, now exceeding both BM25 and dense on this live set. Formal and extended release-gate performance is preserved.

## Bootstrap CI and Blind Holdout

To check whether the post-patch gain is only a small-sample artifact, bootstrap confidence intervals were computed from per-query retrieval details with 10,000 resamples.

Original semantic-abstract set:

- Output: `reports/retrieval_ablation/semantic_abstract_150_after_prod_route_rank_bootstrap_ci`
- Hybrid chunk hit: `0.6533`, 95% CI `[0.58, 0.7333]`.
- Hybrid - BM25 chunk-hit difference: `+0.1867`, 95% CI `[0.08, 0.2867]`, `P(diff > 0)=0.9998`.
- Hybrid - dense chunk-hit difference: `+0.26`, 95% CI `[0.1867, 0.3333]`, `P(diff > 0)=1.0`.

A post-patch blind/unused holdout was also generated from later eligible card rows, not from the 150 examples used during diagnosis:

- Dataset: `data/eval_packs/semantic_abstract_blind_holdout_eval_pack.jsonl`
- Manifest: 150 rows, 100 interaction rows, 50 protein rows, 0 duplicate question groups, 0 explicit `INT/PROT/TBP/STR/CMC` IDs in questions.
- Offsets: interaction offset `100`, protein offset `50`.
- Live index status: existing `rag_documents_bge_m3`, 90,680 rows, WSL `PGHOST=127.0.0.1`, `db_connectable=True`.

Blind holdout live result:

| variant | source hit | answer keyword hit | chunk hit | latency ms |
|---|---:|---:|---:|---:|
| bm25 | 0.9800 | 0.5789 | 0.5600 | 19.86 |
| dense | 0.9800 | 0.4978 | 0.4800 | 2168.93 |
| hybrid | 0.9800 | 0.6900 | 0.7000 | 865.08 |

Blind holdout bootstrap CI:

- Output: `reports/retrieval_ablation/semantic_abstract_blind_holdout_150_after_prod_route_rank_bootstrap_ci`
- Hybrid chunk hit: `0.7000`, 95% CI `[0.6267, 0.7733]`.
- Hybrid - BM25 chunk-hit difference: `+0.1400`, 95% CI `[0.04, 0.24]`, `P(diff > 0)=0.9955`.
- Hybrid - dense chunk-hit difference: `+0.2200`, 95% CI `[0.1467, 0.2933]`, `P(diff > 0)=1.0`.

Interpretation:

> The post-patch hybrid advantage is not limited to the original diagnostic set. On a later-row holdout built after the optimization, hybrid remains above BM25 and dense on chunk-level retrieval, and the paired bootstrap confidence intervals for hybrid chunk-hit gain do not cross zero.

## Current Runtime Blocker

Windows-side `localhost:5432` remains unavailable, but WSL-side live pgvector access works with `PGHOST=127.0.0.1`. Therefore live evaluation should be run through WSL unless Windows port forwarding is restored.

Observed command:

```powershell
$env:PYTHONPATH='src'
$env:PGHOST='localhost'
$env:PGPASSWORD='ragkb'
$env:EMBEDDING_MODEL='..\models\bge-m3-local'
$env:RERANKER_MODEL='..\models\bge-reranker-v2-m3'
python scripts\run_retrieval_ablation.py --dataset data\eval_packs\semantic_abstract_eval_pack.jsonl --output-dir reports\retrieval_ablation\semantic_abstract_5_oracle_route --variants bm25 dense hybrid --max-rows 5 --row-retries 1 --oracle-route-from-tags
```

Observed failure:

```text
psycopg.errors.ConnectionTimeout: connection timeout expired
```

Independent port check:

```text
Test-NetConnection localhost -Port 5432 -> TcpTestSucceeded: False
```

No re-ingest is required. If repeating the live run, use the WSL commands above rather than Windows `localhost`.

The ablation runner now performs a runtime preflight before loading the indexed corpus. If the existing Postgres/pgvector service is unavailable, it writes:

- `run_environment_status.json`
- `run_environment_status.md`

Current preflight evidence:

- Output directory: `reports/retrieval_ablation/semantic_abstract_preflight_blocked`
- `pg_host`: `localhost`
- `pg_port`: `5432`
- `pg_table`: `rag_documents_bge_m3`
- `tcp_reachable`: `False`
- `db_connectable`: `False`
- error: `TCP connection to localhost:5432 failed before DB login.`

This confirms the current blocker is runtime availability of the existing index service, not eval-pack construction, Python syntax, or retrieval-ablation logic.

## Resume Commands

Small smoke:

```powershell
cd <local_repo_path>
$env:PYTHONPATH='src'
$env:PGHOST='localhost'
$env:PGPASSWORD='ragkb'
$env:EMBEDDING_MODEL='..\models\bge-m3-local'
$env:RERANKER_MODEL='..\models\bge-reranker-v2-m3'
python scripts\run_retrieval_ablation.py --dataset data\eval_packs\semantic_abstract_eval_pack.jsonl --output-dir reports\retrieval_ablation\semantic_abstract_20_oracle_route --variants bm25 dense hybrid --max-rows 20 --row-retries 5 --oracle-route-from-tags
```

Full diagnostic run:

```powershell
cd <local_repo_path>
$env:PYTHONPATH='src'
$env:PGHOST='localhost'
$env:PGPASSWORD='ragkb'
$env:EMBEDDING_MODEL='..\models\bge-m3-local'
$env:RERANKER_MODEL='..\models\bge-reranker-v2-m3'
python scripts\run_retrieval_ablation.py --dataset data\eval_packs\semantic_abstract_eval_pack.jsonl --output-dir reports\retrieval_ablation\semantic_abstract_150_oracle_route --variants bm25 dense keyword hybrid hybrid_rerank --row-retries 5 --oracle-route-from-tags
```

Production-like default-routing control:

```powershell
cd <local_repo_path>
$env:PYTHONPATH='src'
$env:PGHOST='localhost'
$env:PGPASSWORD='ragkb'
$env:EMBEDDING_MODEL='..\models\bge-m3-local'
$env:RERANKER_MODEL='..\models\bge-reranker-v2-m3'
python scripts\run_retrieval_ablation.py --dataset data\eval_packs\semantic_abstract_eval_pack.jsonl --output-dir reports\retrieval_ablation\semantic_abstract_150_default_route --variants bm25 dense keyword hybrid hybrid_rerank --row-retries 5
```

## Algorithm-Project Claim Boundary

A defensible algorithm-facing claim today is:

> I built an evaluation-side retrieval ablation framework around FBBP, compared BM25/dense/keyword/hybrid/rerank on formal structured eval packs, and added semantic/paraphrase/hard-negative diagnostics to separate route-classifier failure from within-card-layer ranking. Current evidence shows the formal packs are structured lookup tasks; semantic interaction failures are mainly card-layer routing failures; and on the frozen v2 card corpus, repaired/oracle routing plus hybrid retrieval gives the strongest chunk-level hit on both semantic-hard and semantic-abstract tasks.

Do not claim yet:

- Dense retrieval is globally worse than BM25.
- BM25 proves lexical retrieval is better for all FBBP semantic queries.
- Hybrid-rerank has been fairly tested on semantic-abstract paraphrase tasks.
- The production route classifier has been fixed.
- The offline card-corpus result is a live pgvector-index production result.

Those production-level claims require the live pgvector-index run after `localhost:5432` is reachable again. The evaluation-side route/ranking diagnostic is complete for the frozen v2 card corpus.
