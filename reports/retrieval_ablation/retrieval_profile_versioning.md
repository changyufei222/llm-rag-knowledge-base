# FBBP Retrieval Profile Versioning

This note freezes the expensive benchmark retriever behavior and separates it from the new retrieval-only optimization line.

## Frozen Benchmark Profile

- Profile: `baseline_v1`
- Default behavior: `Settings().retrieval_profile == "baseline_v1"`
- Purpose: reproduce prior expensive benchmark runs and pre-patch retrieval diagnostics.
- Boundary: do not overwrite historical Direct vs RAG benchmark tables with `interaction_hybrid_v2` outputs.

## Optimized Retrieval Profile

- Profile: `interaction_hybrid_v2`
- Enable with: `RETRIEVAL_PROFILE=interaction_hybrid_v2`
- Or run ablation with: `--retrieval-profile interaction_hybrid_v2`
- Scope: retrieval-only optimization over the existing live `rag_documents_bge_m3` index.
- Changes:
  - guarded interaction-intent route override for strong interaction evidence queries;
  - within-layer lexical-overlap priority in hybrid merging;
  - candidate pool expanded to at least 20 before final top-k selection.

## Evidence Status

The old default/repaired/oracle table is still valid as pre-patch failure diagnosis:

- default dense/hybrid source hit exposed the route bottleneck;
- repaired/oracle routing showed that source hit can recover when interaction-card routing is corrected;
- oracle hybrid still below BM25 showed that live within-layer ranking also needed optimization.

The optimized profile is supported by post-patch retrieval-only evidence:

- original semantic-abstract 150: hybrid chunk hit `0.6533`, above BM25 `0.4667` and dense `0.3933`;
- blind/unused holdout 150: hybrid chunk hit `0.7000`, above BM25 `0.5600` and dense `0.4800`;
- paired bootstrap intervals for hybrid chunk-hit gains over BM25/dense do not cross zero.

## Regression Smoke

Profile smoke on the first 20 semantic-abstract examples:

| profile | dense source hit | hybrid source hit | hybrid chunk hit |
|---|---:|---:|---:|
| `baseline_v1` | 0.35 | 0.35 | 0.15 |
| `interaction_hybrid_v2` | 1.00 | 1.00 | 0.70 |

Interpretation:

> `baseline_v1` remains available for reproducing the old benchmark behavior, while `interaction_hybrid_v2` must be explicitly enabled for the new retrieval optimization experiments.
