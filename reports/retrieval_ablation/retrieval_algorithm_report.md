# FBBP Retrieval Algorithm Report

## Executive Summary

This report summarizes a retrieval-only algorithm line for the FBBP RAG system. The expensive historical benchmark is kept frozen under `baseline_v1`; the new optimization is isolated as `interaction_hybrid_v2`.

Main conclusion:

> On the existing 90,680-row FBBP pgvector index, semantic/paraphrase interaction queries exposed two retrieval bottlenecks: incorrect interaction-card routing and weak within-layer hybrid ranking. A versioned optimized profile, `interaction_hybrid_v2`, adds guarded interaction routing and within-layer lexical-overlap hybrid ranking. It improves live semantic-abstract hybrid chunk hit from `0.2467` to `0.6533` on the original 150-query diagnostic set, and reaches `0.7000` on a later-row 150-query holdout, without rebuilding the database, re-ingesting documents, modifying the ontology, or overwriting the frozen benchmark.

## Versioning

| profile | status | purpose | default |
|---|---|---|---|
| `baseline_v1` | frozen | reproduce historical expensive benchmark and pre-patch diagnostics | yes |
| `interaction_hybrid_v2` | optimized | retrieval-only algorithm experiment for semantic interaction queries | no |

How to enable the optimized profile:

```powershell
python scripts\run_retrieval_ablation.py --retrieval-profile interaction_hybrid_v2
```

or:

```powershell
$env:RETRIEVAL_PROFILE='interaction_hybrid_v2'
```

Boundary:

- Historical Direct vs RAG benchmark tables should remain attributed to `baseline_v1`.
- `interaction_hybrid_v2` should be reported as a retrieval-only optimization, not as a rerun of the expensive LLM benchmark.
- No database rebuild, ontology edit, or re-ingest was used for the optimized results.

## Task And Metrics

The evaluation targets semantic/paraphrase retrieval over FBBP card evidence, especially interaction-centered evidence cards.

Metrics:

| metric | meaning |
|---|---|
| `source_hit_rate` | whether retrieved contexts include the expected source file, e.g. `interaction_cards_v2.jsonl` |
| `chunk_hit_rate` | whether retrieved contexts include the expected exact card/chunk |
| `answer_keyword_hit_rate` | whether extractive answer contains expected identifying terms |
| `answer_rate` | whether retrieval produced an extractive answer rather than refusal |
| `latency_ms` | per-query retrieval latency |

Primary metric for this algorithm line:

> `chunk_hit_rate`, because this task is evidence-card retrieval rather than only source-level lookup.

## Method

The optimized method is:

> Guarded Interaction Routing with Within-Layer Hybrid Ranking.

It has three components:

| component | role | guardrail |
|---|---|---|
| Guarded interaction route override | routes strong interaction-evidence queries to `interaction_card_v2` | only strong phrases such as `interaction evidence`, `interaction-centered`, `binder-target`, `target case`, `blocking-activity`, `inhibitory status` trigger override |
| Within-layer lexical-overlap priority | improves ordering among candidates returned from the same live index layer | uses query-content token overlap only after retrieval, not by editing the index |
| Expanded candidate pool | retrieves at least 20 candidates before final top-k selection | enabled only in `interaction_hybrid_v2` |

Important design choice:

> Ambiguous `affinity` alone does not force interaction routing unless paired with `evidence`, `target`, or `interaction`.

## Pre-Patch Diagnosis

The original live pgvector run showed that dense/hybrid failures were not simply embedding failures. They were primarily route-limited, and then ranking-limited after routing was corrected.

Existing index:

| item | value |
|---|---|
| table | `rag_documents_bge_m3` |
| rows | 90,680 |
| access path | WSL PostgreSQL, `PGHOST=127.0.0.1` |
| database rebuild | no |
| re-ingest | no |

Pre-patch semantic-abstract 150:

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

Interpretation:

- Default dense/hybrid source hit of `0.5867` exposed an interaction-card routing bottleneck.
- Repaired/oracle routing recovered dense/hybrid source hit to about `0.97-0.99`.
- Oracle hybrid still remained below BM25 on chunk hit, so route repair alone was not enough.
- The real optimization target was: first fix interaction routing, then improve within-layer ranking inside the live index.

## Post-Patch Live Results

### Original Semantic-Abstract Set

Output:

`reports/retrieval_ablation/semantic_abstract_150_after_prod_route_rank`

| variant | source hit | answer keyword hit | chunk hit | latency ms |
|---|---:|---:|---:|---:|
| bm25 | 0.9867 | 0.4344 | 0.4667 | 23.30 |
| dense | 0.9867 | 0.4533 | 0.3933 | 1504.81 |
| hybrid | 0.9867 | 0.6889 | 0.6533 | 956.03 |

Improvement relative to pre-patch default:

| variant | source hit before | source hit after | chunk hit before | chunk hit after |
|---|---:|---:|---:|---:|
| dense | 0.5867 | 0.9867 | 0.2400 | 0.3933 |
| hybrid | 0.5867 | 0.9867 | 0.2467 | 0.6533 |

### Later-Row Holdout

Output:

`reports/retrieval_ablation/semantic_abstract_blind_holdout_150_after_prod_route_rank`

Holdout construction:

| property | value |
|---|---|
| samples | 150 |
| interaction rows | 100 |
| protein rows | 50 |
| duplicate question groups | 0 |
| explicit IDs in questions | 0 |
| interaction offset | 100 |
| protein offset | 50 |

Live holdout result:

| variant | source hit | answer keyword hit | chunk hit | latency ms |
|---|---:|---:|---:|---:|
| bm25 | 0.9800 | 0.5789 | 0.5600 | 19.86 |
| dense | 0.9800 | 0.4978 | 0.4800 | 2168.93 |
| hybrid | 0.9800 | 0.6900 | 0.7000 | 865.08 |

Interpretation:

> The optimized hybrid retrieval remains stronger than BM25 and dense on a later-row holdout that was not used in the original diagnosis.

## Bootstrap Confidence Intervals

Bootstrap settings:

| item | value |
|---|---|
| resamples | 10,000 |
| seed | 20260519 |
| unit | per-query retrieval detail |
| comparison | paired difference by query ID |

Original semantic-abstract 150:

| comparison | metric | observed diff | 95% CI | P(diff > 0) |
|---|---|---:|---:|---:|
| hybrid - BM25 | chunk hit | +0.1867 | [0.08, 0.2867] | 0.9998 |
| hybrid - dense | chunk hit | +0.2600 | [0.1867, 0.3333] | 1.0000 |
| hybrid - BM25 | answer keyword hit | +0.2544 | [0.1822, 0.3267] | 1.0000 |
| hybrid - dense | answer keyword hit | +0.2356 | [0.1778, 0.2956] | 1.0000 |

Later-row holdout 150:

| comparison | metric | observed diff | 95% CI | P(diff > 0) |
|---|---|---:|---:|---:|
| hybrid - BM25 | chunk hit | +0.1400 | [0.04, 0.24] | 0.9955 |
| hybrid - dense | chunk hit | +0.2200 | [0.1467, 0.2933] | 1.0000 |
| hybrid - BM25 | answer keyword hit | +0.1111 | [0.0422, 0.1822] | 0.9992 |
| hybrid - dense | answer keyword hit | +0.1922 | [0.1311, 0.2545] | 1.0000 |

Conclusion:

> The hybrid improvement is not just a small-sample mean fluctuation. On both the original diagnostic set and the later-row holdout, paired bootstrap confidence intervals for hybrid chunk-hit improvement over BM25/dense do not cross zero.

## Regression Gates

The optimized retrieval profile was checked against existing structured release gates.

| dataset | bm25 source hit | dense source hit | hybrid source hit |
|---|---:|---:|---:|
| `formal_eval_pack.jsonl` | 1.0000 | 1.0000 | 1.0000 |
| `extended_eval_pack.jsonl` | 0.9933 | 0.9933 | 0.9933 |

Interpretation:

> The semantic interaction optimization did not degrade the existing formal and extended structured retrieval gates.

## What This Does And Does Not Prove

Supported claims:

- The pre-patch FBBP retriever had a real interaction-card routing bottleneck for semantic/paraphrase queries.
- Route repair alone was insufficient; within-layer ranking also mattered on the live index.
- `interaction_hybrid_v2` improves hybrid chunk-level evidence retrieval on semantic interaction tasks.
- The improvement is observed on the live 90,680-row pgvector index and on a later-row holdout.
- The expensive historical benchmark can remain frozen under `baseline_v1`.

Unsupported or over-strong claims:

- This does not prove that dense retrieval universally beats BM25.
- This does not rerun or replace the previous expensive Direct vs RAG benchmark.
- This does not prove open-domain generalization outside the FBBP card corpus.
- This does not prove answer-generation quality improvement across all LLM providers, because the new experiments are retrieval-only.

Recommended wording:

> This is a domain-specific retrieval routing and ranking optimization for FBBP interaction-card evidence retrieval.

Avoid saying:

> We solved RAG retrieval generally.

## Paper-Ready Methods Text

We performed a retrieval-only error analysis on the FBBP RAG system using the existing 90,680-row `rag_documents_bge_m3` pgvector index. To avoid confounding retrieval changes with database construction, we did not rebuild the database, re-ingest documents, or modify the ontology. We first evaluated BM25, dense, and hybrid retrieval on semantic-abstract interaction queries. The pre-patch results showed that dense and hybrid retrieval were primarily limited by interaction-card routing: default dense/hybrid source hit was 0.5867, while repaired/oracle routing restored source hit to approximately 0.97-0.99. However, oracle hybrid chunk hit remained below BM25, indicating that within-layer ranking also required optimization.

We therefore introduced a versioned retrieval profile, `interaction_hybrid_v2`, consisting of guarded interaction-intent routing, within-layer lexical-overlap hybrid ranking, and an expanded pre-top-k candidate pool. The route override is only triggered by strong interaction-evidence phrasing, while ambiguous affinity wording alone is not sufficient. Historical benchmark behavior remains frozen under `baseline_v1`.

## Paper-Ready Results Text

On the original 150-query semantic-abstract diagnostic set, `interaction_hybrid_v2` improved hybrid chunk hit from 0.2467 to 0.6533 and restored dense/hybrid source hit from 0.5867 to 0.9867. Post-patch hybrid retrieval outperformed BM25 and dense on chunk hit, with BM25 at 0.4667, dense at 0.3933, and hybrid at 0.6533. On a later-row 150-query holdout with no explicit card IDs in the questions, hybrid reached a chunk hit of 0.7000, compared with 0.5600 for BM25 and 0.4800 for dense. Paired bootstrap confidence intervals over 10,000 resamples showed that the hybrid chunk-hit gain over BM25 did not cross zero on either the original set, +0.1867 with 95% CI [0.08, 0.2867], or the holdout set, +0.1400 with 95% CI [0.04, 0.24].

## Resume Bullets

- Designed a retrieval-only ablation protocol for FBBP RAG, comparing BM25, dense, and hybrid retrieval on semantic/paraphrase interaction-card evidence queries over a live 90,680-row pgvector index.
- Identified a two-stage retrieval failure mode: dense/hybrid interaction queries were first limited by card-layer routing, and then by within-layer candidate ranking after route correction.
- Implemented a versioned optimized retrieval profile, `interaction_hybrid_v2`, with guarded interaction routing and within-layer lexical-overlap hybrid ranking while preserving historical benchmark behavior under `baseline_v1`.
- Improved live hybrid chunk-level evidence retrieval from 0.2467 to 0.6533 on a 150-query semantic-abstract diagnostic set, and achieved 0.7000 chunk hit on a separate 150-query later-row holdout.
- Validated retrieval improvements with paired bootstrap confidence intervals and regression checks, without rebuilding the database, re-ingesting documents, or rerunning expensive LLM benchmark tables.

## Interview Explanation

Short answer:

> I found that my RAG was not uniformly weak; the weakness was localized. Semantic interaction queries were often routed to the wrong evidence layer, and even after correcting the route, the live index needed better within-layer ranking. I kept the old benchmark frozen as `baseline_v1`, then introduced `interaction_hybrid_v2` as a separate retrieval profile. On the live FBBP pgvector index, this raised hybrid chunk-hit from 0.2467 to 0.6533, and the gain held on a 150-query holdout with bootstrap confidence intervals that did not cross zero.

If asked whether this means the old RAG was bad:

> It means the old RAG had a real, diagnosable retrieval weakness for semantic interaction-card queries. The structured benchmark was still stable, but the semantic/paraphrase setting exposed a routing and ranking gap. I treated that as a failure-analysis problem rather than hiding it, then fixed it in a versioned retrieval profile so the old benchmark remains reproducible.

## Artifact Map

| artifact | purpose |
|---|---|
| `src/ragkb/config.py` | defines `retrieval_profile`, defaulting to `baseline_v1` |
| `src/ragkb/retrieval/retriever.py` | implements `interaction_hybrid_v2` guarded route and ranking logic |
| `scripts/run_retrieval_ablation.py` | supports `--retrieval-profile` and records profile in outputs |
| `scripts/bootstrap_retrieval_ablation_ci.py` | computes bootstrap confidence intervals from retrieval details |
| `scripts/build_semantic_hard_eval_pack.py` | supports offset-based semantic holdout generation |
| `reports/retrieval_ablation/retrieval_profile_versioning.md` | freezes version boundaries |
| `reports/retrieval_ablation/semantic_hard_diagnostic_report.md` | detailed diagnostic and evidence report |

