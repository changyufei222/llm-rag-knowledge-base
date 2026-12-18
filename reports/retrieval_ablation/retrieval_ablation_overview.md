# FBBP Retrieval Ablation Overview

## Scope

This ablation reuses the existing prepared FBBP pgvector index and does not rebuild or re-ingest the database.

Compared retrieval variants:

- `bm25`: in-script Okapi BM25 lexical baseline over the same indexed corpus
- `dense`: pgvector semantic retrieval, reranker disabled
- `keyword`: existing exact/substring keyword retrieval
- `hybrid`: semantic + keyword merge with configured hybrid weights
- `hybrid_rerank`: hybrid retrieval plus FlagEmbedding reranker

## Main Formal Set

Dataset: `data/eval_packs/formal_eval_pack.jsonl`

Output: `reports/retrieval_ablation/formal_120`

| variant | samples | answer_rate | source_hit | answer_keyword_hit | char_f1 | latency_ms |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 120 | 1.0000 | 1.0000 | 1.0000 | 0.2459 | 9.42 |
| dense | 120 | 1.0000 | 1.0000 | 1.0000 | 0.2459 | 1252.94 |
| keyword | 120 | 1.0000 | 1.0000 | 1.0000 | 0.2459 | 459.78 |
| hybrid | 120 | 1.0000 | 1.0000 | 1.0000 | 0.2459 | 463.51 |
| hybrid_rerank | 120 | 1.0000 | 1.0000 | 1.0000 | 0.2459 | 1998.39 |

## Extended Validation Set

Dataset: `data/eval_packs/extended_eval_pack.jsonl`

Output: `reports/retrieval_ablation/extended_300`

| variant | samples | answer_rate | source_hit | answer_keyword_hit | char_f1 | latency_ms |
|---|---:|---:|---:|---:|---:|---:|
| bm25 | 300 | 1.0000 | 0.9933 | 0.9933 | 0.2467 | 8.46 |
| dense | 300 | 0.9933 | 0.9933 | 0.9933 | 0.2502 | 753.33 |
| keyword | 300 | 0.9933 | 0.9933 | 0.9933 | 0.2502 | 450.13 |
| hybrid | 300 | 0.9933 | 0.9933 | 0.9933 | 0.2502 | 455.68 |
| hybrid_rerank | 300 | 0.9933 | 0.9933 | 0.9933 | 0.2502 | 1485.83 |

## Interpretation

The corrected trend is stable across the 120-question formal set and the 300-question extended set.

- BM25 is the fastest and reaches the same aggregate hit level as the neural retrieval variants after applying the same formal card-layer routing constraints.
- Dense retrieval, keyword retrieval, and hybrid retrieval all recover the expected evidence on the fixed formal set and nearly all extended-set rows.
- Hybrid retrieval does not improve aggregate hit metrics over BM25 or keyword retrieval on these ID-heavy fixed eval packs, but it remains useful as the production default because it combines lexical exact-match behavior with semantic fallback.
- Hybrid plus reranking does not improve the aggregate hit metrics on these fixed sets, while adding substantial latency.
- The result shows that the current formal/extended eval packs are dominated by structured entity and identifier lookup. They are good release gates, but not sufficient to prove semantic retrieval superiority.

## Resume-Safe Claim

The safe algorithm-facing claim is:

> On a frozen 120-question formal set and a 300-question extended validation set, I compared BM25, dense, keyword, hybrid, and hybrid+rerank retrieval over the same FBBP index. After constraining all methods to the same formal card layer, BM25 was the fastest and matched the neural retrieval variants on aggregate source-hit and answer-keyword-hit metrics, showing that the current eval packs are primarily structured ID/entity lookup tests. Hybrid retrieval remains the safer production default for mixed lexical-plus-semantic queries, while reranking did not improve aggregate quality on these fixed sets and mainly increased latency.

## Caveat From The First Run

An earlier BM25 run produced near-zero source-hit because it searched the full mixed corpus and returned legacy `ragppi_ingest.csv` rows while the formal eval expected `interaction_cards_v2.jsonl` and `protein_cards_v2.jsonl`. That was a baseline construction error, not a valid BM25 failure. The current table uses the same formal card-layer routing constraints for BM25 as the other retrievers.

## Semantic Diagnostic Addendum

Additional diagnostic report:

- `reports/retrieval_ablation/semantic_hard_diagnostic_report.md`

Completed route-stress run:

- Dataset: `data/eval_packs/semantic_hard_eval_pack.jsonl`
- Output: `reports/retrieval_ablation/semantic_hard_150`
- Main finding: dense, keyword, hybrid, and hybrid+rerank mostly routed paraphrased interaction-evidence questions to `protein_cards_v2.jsonl` instead of `interaction_cards_v2.jsonl`. This is a card-layer routing diagnosis, not proof that dense semantic ranking is intrinsically worse than BM25.

Prepared fairer semantic-abstract pack:

- Dataset: `data/eval_packs/semantic_abstract_eval_pack.jsonl`
- Samples: 150
- Explicit `INT/PROT/TBP/STR/CMC` IDs in questions: 0
- Duplicate question groups: 0
- Purpose: reduce direct identifier/name leakage before comparing default routing against oracle card-layer routing.

DB-free route-classifier diagnostic:

- `semantic_hard_eval_pack.jsonl`: overall route accuracy 0.34; interaction route accuracy 0.01; protein route accuracy 1.00.
- `semantic_abstract_eval_pack.jsonl`: overall route accuracy 0.60; interaction route accuracy 0.40; protein route accuracy 1.00.
- This independently confirms that the dense/hybrid failure mode is dominated by card-layer routing for paraphrased interaction-evidence questions.

Evaluation-only repair control:

- `semantic_hard_eval_pack.jsonl` with `--repair-interaction-intent`: overall route accuracy 0.9933; interaction route accuracy 1.00; protein route accuracy 0.98.
- `semantic_abstract_eval_pack.jsonl` with `--repair-interaction-intent`: overall route accuracy 0.9867; interaction route accuracy 1.00; protein route accuracy 0.96.
- This is not a production RAG change. It is a diagnostic control showing that a targeted interaction-intent layer can recover the intended card layer, with a small false-positive risk on protein questions containing affinity/blocking wording.

Offline card-corpus retrieval ablation:

- Script: `scripts/run_offline_card_retrieval_ablation.py`
- Scope: evaluation-side diagnostic over existing `interaction_cards_v2.jsonl` and `protein_cards_v2.jsonl`; no pgvector access, no ingest, no production retriever changes.
- `semantic_abstract` oracle route: hybrid chunk hit 0.7333, BM25 0.5333, dense 0.3933.
- `semantic_hard` oracle route: hybrid chunk hit 0.8667, BM25 0.7533, dense 0.8200.
- This confirms that once the card layer is fixed, hybrid retrieval is the strongest diagnostic configuration on these semantic/paraphrase card tasks.

Pre-patch live pgvector semantic-abstract result:

- Existing index: `rag_documents_bge_m3`, 90,680 rows, accessed from WSL with `PGHOST=127.0.0.1`.
- Default dense/hybrid source hit is 0.5867, confirming a real route bottleneck on the live index.
- Repaired/oracle route restores dense/hybrid source hit to about 0.9733-0.9867.
- Live oracle chunk hit: BM25 0.4667, dense 0.3933, hybrid 0.4200.
- Pre-patch live conclusion: hybrid improved over dense after route was fixed, but BM25 remained the strongest chunk-hit baseline on this semantic-abstract set. This motivated the production within-layer ranking patch below.

Production route/ranking patch:

- Guarded interaction-intent route override added in `src/ragkb/retrieval/retriever.py`.
- Hybrid now uses within-layer lexical-overlap priority and a larger per-route candidate pool before final top-k selection.
- Post-patch live semantic-abstract result: BM25 chunk hit 0.4667, dense 0.3933, hybrid 0.6533.
- Post-patch dense/hybrid source hit: 0.9867, up from 0.5867 before the route patch.
- Formal 120 and extended 300 source/answer-hit release gates remain unchanged at 1.0000 and 0.9933 respectively.

Bootstrap and blind holdout:

- Original semantic-abstract paired bootstrap: hybrid - BM25 chunk-hit difference `+0.1867`, 95% CI `[0.08, 0.2867]`; hybrid - dense `+0.26`, 95% CI `[0.1867, 0.3333]`.
- Post-patch blind/unused holdout: 150 later-row semantic-abstract examples, 100 interaction + 50 protein, 0 duplicate questions, 0 explicit IDs in questions.
- Blind holdout live result: BM25 chunk hit `0.5600`, dense `0.4800`, hybrid `0.7000`.
- Blind holdout paired bootstrap: hybrid - BM25 chunk-hit difference `+0.1400`, 95% CI `[0.04, 0.24]`; hybrid - dense `+0.2200`, 95% CI `[0.1467, 0.2933]`.

Runtime note:

- Windows-side `localhost:5432` was not reachable in this session: `Test-NetConnection localhost -Port 5432` returned `TcpTestSucceeded: False`.
- Live pgvector evaluation was run successfully through WSL with `PGHOST=127.0.0.1` against the existing `rag_documents_bge_m3` index.
- No re-ingest or index rebuild was needed for the post-patch results above.

Updated safe claim:

> The current evidence supports a four-part conclusion: the 120/300 formal packs are structured lookup release gates; semantic route diagnostics exposed a real dense/hybrid card-layer routing failure; a guarded production route patch restores dense/hybrid source hit on semantic-abstract queries; and the within-layer hybrid ranking patch lifts hybrid chunk hit to 0.6533, above BM25 and dense on the live semantic-abstract set, while preserving formal and extended release-gate quality.
