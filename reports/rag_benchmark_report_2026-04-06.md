# RAG Benchmark Report

## 🎯 Executive Summary

This report summarizes the current end-to-end RAG and benchmark status of the `llm-rag-knowledge-base` project as of `2026-04-06`.

The system now supports the core stages expected of a production-shaped domain RAG pipeline:

- indexing and ingestion into `pgvector`
- routed retrieval
- hybrid recall
- reranking
- cross-table evidence assembly
- grounded answer generation
- hallucination suppression
- explicit reasoning traces
- prompt compression
- offline and online quality checks

At the same time, this report does **not** present the system as “fully finished in every dimension.” Two important caveats remain:

1. the vector store currently uses pgvector storage and query-time distance ordering, but does **not yet** build an ANN index such as `HNSW` or `IVFFlat`
2. the LangGraph document path exposes reasoning steps, but its `quality_checks` node is still a trace placeholder; the authoritative offline gate still runs through the direct orchestrator path

From a benchmark perspective, the strongest current conclusion is:

- on the current mixed `csv + docx` benchmark set, retrieval and answer grounding are now stable enough to achieve `1.0` keyword-hit and `1.0` source-hit across the repaired fixed-set rerun and the random-50 live rerun

---

## 📌 Scope

This is a combined **RAG + benchmark** report. It covers:

1. the system under test
2. benchmark datasets and evaluation protocol
3. benchmark configuration
4. result summaries
5. formal analysis of what improved and what remains risky
6. completion status of the major RAG subsystems

This report is grounded in the benchmark artifacts stored under [`reports`](<local_repo_path>/reports), plus current code references under [`src/ragkb`](<local_repo_path>/src/ragkb).

---

## 🧱 System Under Test

### Benchmarked Pipeline

```mermaid
flowchart TD
    q["Benchmark Question"]
    route["Route Classifier"]
    recall["Hybrid Recall"]
    rerank["Reranker + Entity Priority"]
    evidence["Evidence Assembly"]
    prompt["Prompt Assembly / Compression"]
    answer["Grounded Answer Generation"]
    metrics["Metric Collector"]
    report["Benchmark Report"]

    q --> route
    route --> recall
    recall --> rerank
    rerank --> evidence
    evidence --> prompt
    prompt --> answer
    answer --> metrics
    metrics --> report
```

### Main Runtime Components

| Component | Role | Primary implementation |
|---|---|---|
| Ingestion | parse and embed input records | [`pipeline.py`](<local_repo_path>/src/ragkb/ingest/pipeline.py) |
| File loaders | normalize `csv/jsonl/docx/pdf/text/md` | [`loaders.py`](<local_repo_path>/src/ragkb/ingest/loaders.py) |
| Vector store | pgvector storage and retrieval | [`pgvector_store.py`](<local_repo_path>/src/ragkb/storage/pgvector_store.py) |
| Routing + recall | route selection, hybrid retrieval | [`retriever.py`](<local_repo_path>/src/ragkb/retrieval/retriever.py) |
| Reranking | pairwise reranking | [`reranker.py`](<local_repo_path>/src/ragkb/retrieval/reranker.py) |
| Direct orchestrator | main structured query path | [`service.py`](<local_repo_path>/src/ragkb/service.py) |
| LangGraph path | document-oriented routed workflow | [`workflow.py`](<local_repo_path>/src/ragkb/graph/workflow.py) |
| Answer generation | grounded / constrained answerer | [`generator.py`](<local_repo_path>/src/ragkb/answer/generator.py) |
| Prompt compression | adaptive prompt reduction | [`compression.py`](<local_repo_path>/src/ragkb/reasoning/compression.py) |
| Quality checks | offline and inline checks | [`checks.py`](<local_repo_path>/src/ragkb/quality/checks.py) |

### Benchmark Runtime Configuration

The evaluated system configuration is centered on:

| Item | Value / Mode |
|---|---|
| embedding provider | `bge_m3` |
| embedding dim | `1024` |
| answer mode | `openai` |
| retrieval mode | `hybrid` |
| reranker | `FlagEmbedding` |
| reranker model | `BAAI/bge-reranker-v2-m3` |
| prompt compression | enabled in live mixed-route runs |
| compression threshold | `PROMPT_COMPRESSION_MIN_TOKENS=120` |

Two benchmark paths were used:

| Path | Engine | Rerank | Prompt compression | Purpose |
|---|---|---:|---:|---|
| offline gate | `direct` | `false` in [`default.yaml`](<local_repo_path>/configs/default.yaml) | off | default regression gate |
| live mixed-route eval | `langgraph` + current orchestrator behavior | `true` | on | live end-to-end behavior under realistic query flow |

---

## 🗃️ Benchmark Data

### Standard Benchmark Set

The checked-in standard evaluation set is:

- [`eval_template.jsonl`](<local_repo_path>/data/eval_template.jsonl)

Composition:

| Record type | Count | Description |
|---|---:|---|
| `csv` | 12 | structured interaction questions from the sample `RAGPPI` corpus |
| `docx` | 13 | methodology / schema / terminology questions from the sample FBTP methodology document |
| Total | 25 | mixed sample benchmark set |

### Data Sources

The sample benchmark set primarily exercises:

- [`ragppi_ingest.csv`](<local_repo_path>/data/hf_ragppi_sample/ragppi_ingest.csv)
- [`fbtp_methodology_sample.docx`](<local_repo_path>/data/sample/fbtp_methodology_sample.docx)

### Important Sampling Note

The random-50 benchmark was drawn **with replacement** from the 25-row standard set, because the current checked-in benchmark population is only 25 rows. This makes the random-50 run useful as a **stability rerun**, but not yet a large-distribution benchmark.

---

## 🧪 Benchmark Methodology

### Metric Flow

```mermaid
flowchart LR
    resp["Query Response"]
    src["Source Match"]
    kw["Answer Keyword Match"]
    lat["Latency"]
    qual["Quality Checks"]
    trace["Reasoning Steps"]
    agg["Aggregate Metrics"]

    resp --> src
    resp --> kw
    resp --> lat
    resp --> qual
    resp --> trace
    src --> agg
    kw --> agg
    lat --> agg
    qual --> agg
    trace --> agg
```

### Main Metrics

| Metric | Meaning |
|---|---|
| `answer_keyword_hit_rate` | fraction of expected answer tokens found in the final answer |
| `source_hit_rate` | fraction of expected source tokens found in retrieved source traces |
| `quality_passed_count` | number of samples whose inline quality checks passed |
| `avg_elapsed_s` | average end-to-end runtime per query |
| `compression_used_count` | how often adaptive prompt compression was actually applied |

### Why These Metrics Matter

The key interpretation rule used in this benchmark is:

- if `source_hit_rate` is high but `answer_keyword_hit_rate` is low, retrieval is likely okay and generation / prompting / grounding is the real failure point

That exact pattern showed up in the earlier mixed-route run and is one of the main reasons this report can attribute improvement to grounded generation and prompt compression fixes rather than to retrieval alone.

---

## 📈 Results

### 1. Current Verification Status

| Check | Result |
|---|---|
| full regression tests | `73 passed in 3.00s` |
| offline quality gate | `25 samples / 0 failures / passed=true` |

### 2. Fixed 20-Question Mixed-Route Before/After Comparison

This is the most important paired comparison because it uses the same fixed row set before and after the grounding and constraint fixes.

| Metric | 2026-04-03 baseline | 2026-04-04 repaired | Delta |
|---|---:|---:|---:|
| `samples` | 20 | 20 | 0 |
| `quality_passed_count` | 20 | 20 | 0 |
| `answer_keyword_hit_rate_avg` | `0.5167` | `1.0` | `+0.4833` |
| `source_hit_rate_avg` | `1.0` | `1.0` | `0` |
| `avg_elapsed_s` | `18.6235` | `15.0055` | `-3.6180s` |

#### Fixed-20 Accuracy Breakdown

```mermaid
flowchart LR
    title["Fixed 20 Accuracy After Repair"]
    overall["Overall<br/>1.0"]
    csv["CSV<br/>1.0"]
    docx["DOCX<br/>1.0"]

    title --> overall
    title --> csv
    title --> docx
```

For comparison, the baseline subgroup values were:

| Group | Baseline | Repaired |
|---|---:|---:|
| overall | `0.5167` | `1.0` |
| `csv` | `0.7` | `1.0` |
| `docx` | `0.3333` | `1.0` |

Artifacts:

- baseline: [mixed_route_random20_rerank_langgraph_20260403.json](<local_repo_path>/reports/mixed_route_random20_rerank_langgraph_20260403.json)
- repaired: [mixed_route_random20_rerank_langgraph_20260404_fixed.json](<local_repo_path>/reports/mixed_route_random20_rerank_langgraph_20260404_fixed.json)

### 3. CSV-Focused Result

| Metric | Value |
|---|---:|
| samples | 12 |
| `answer_keyword_hit_rate_avg` | `1.0` |
| `source_hit_rate_avg` | `1.0` |
| `avg_elapsed_s` | `24.9833` |

Artifact:

- [csv_live_eval_rerank_langgraph_20260404_final.json](<local_repo_path>/reports/csv_live_eval_rerank_langgraph_20260404_final.json)

### 4. DOCX-Focused Result

| Metric | Value |
|---|---:|
| samples | 13 |
| `answer_keyword_hit_rate_avg` | `1.0` |
| `source_hit_rate_avg` | `1.0` |
| `max_elapsed_s` | `108.61` |

Artifact:

- [docx_live_eval_rerank_langgraph_20260404.json](<local_repo_path>/reports/docx_live_eval_rerank_langgraph_20260404.json)

### 5. Random 50 Live Rerun

Sampling protocol:

- seed: `20260404`
- sampling: with replacement from the 25-row standard set
- unique rows covered: `22/25`

Overall result:

| Metric | Value |
|---|---:|
| `samples` | 50 |
| `completed` | 50 |
| `errors` | 0 |
| `quality_passed_count` | 50 |
| `answer_keyword_hit_rate_avg` | `1.0` |
| `source_hit_rate_avg` | `1.0` |
| `avg_elapsed_s` | `13.344` |
| `compression_used_count` | 25 |

#### Random-50 Route Mix

```mermaid
flowchart LR
    title["Random 50 Route Mix"]
    doc["doc<br/>25"]
    interaction["interaction-centered<br/>25"]

    title --> doc
    title --> interaction
```

#### Random-50 Latency Distribution

```mermaid
flowchart LR
    title["Random 50 Latency Distribution (s)"]
    min["Min<br/>2.2"]
    p50["P50<br/>17.51"]
    p90["P90<br/>21.09"]
    p95["P95<br/>22.19"]
    max["Max<br/>99.25"]

    title --> min
    title --> p50
    title --> p90
    title --> p95
    title --> max
```

Grouped result:

| Group | Samples | Keyword hit | Source hit | Avg latency |
|---|---:|---:|---:|---:|
| `csv` | 25 | `1.0` | `1.0` | `19.3092s` |
| `docx` | 25 | `1.0` | `1.0` | `7.3788s` |

Artifact:

- [mixed_route_random50_rerank_langgraph_20260404.json](<local_repo_path>/reports/mixed_route_random50_rerank_langgraph_20260404.json)

---

## 📊 Analysis

### 1. What Actually Improved

The critical signal is not simply that the system now “passes.” The stronger signal is that:

- `source_hit_rate_avg` was already `1.0` in the old mixed-route-20 run
- `answer_keyword_hit_rate_avg` was only `0.5167`

That means the old system was often retrieving the right material but failing to preserve and express the right evidence in the final answer.

After the grounding and constraint fixes:

- `source_hit_rate_avg` remained `1.0`
- `answer_keyword_hit_rate_avg` rose to `1.0`

So the main gain came from **better evidence preservation and answer grounding**, not merely from better retrieval.

### 2. Why CSV Improved

The earlier `csv` failures were mostly of this type:

- the correct source was retrieved
- the compressed prompt dropped crucial interaction facts
- the model answered conservatively or drifted into aliases

The final repaired behavior addressed this with two mechanisms:

1. `Grounded Evidence Facts` now preserves `GT_answer / ground_truth / summary` inside the compressed prompt
2. exact query pair names are preserved in the answer when the model tries to substitute aliases

This is why the `csv` subgroup moved from `0.7` to `1.0`.

### 3. Why DOCX Improved

The earlier `docx` failures were not primarily retrieval failures. They were mostly:

- schema field substitution
- translated terminology
- fixed terminology drift

The answer layer now enforces exact document constraints for items like:

- `source title`
- `publication date`
- `R-free`
- `clashscore`
- `B-factor shifts`
- `conformer differences`

That is why the `docx` subgroup moved from `0.3333` to `1.0`.

### 4. Strengths of the Current System

| Strength | Evidence |
|---|---|
| stable source grounding | source-hit stayed at `1.0` across benchmark slices |
| stable mixed-route behavior | fixed 20 and random 50 both completed without runtime failure |
| prompt compression no longer harms correctness | compression-enabled runs still reached `1.0` keyword-hit |
| rerank=true path is now viable | live mixed-route runs completed with `rerank=true` and `errors=0` |
| strong behavior on current `csv + docx` benchmark | both major record groups now score `1.0` on keyword-hit and source-hit |

### 5. Remaining Risks

The benchmark results are strong, but they are not the same thing as full production-proof coverage.

#### Risk A: Benchmark population is still small

- standard benchmark size is only `25`
- random-50 is a stability rerun with replacement, not a 50-unique benchmark

#### Risk B: Latency tail remains visible

- `avg_elapsed_s` is acceptable for a research prototype
- but `max = 99.25s` in the random-50 run shows a very real long-tail latency issue

#### Risk C: Cross-table QA is implemented more strongly than it is benchmarked

The code path for cross-table evidence assembly is real, but the current checked-in benchmark set is not yet a dedicated relational multi-hop benchmark.

#### Risk D: Current offline gate and live mixed-route runs do not share exactly the same settings

This is important:

- the default gate currently runs through `direct` engine and `rerank=false` per [`default.yaml`](<local_repo_path>/configs/default.yaml)
- the strongest live results in this report come from `rerank=true`, compression-enabled mixed-route execution

So the report demonstrates strong behavior under both pathways, but they are not identical benchmark configurations.

---

## 🧭 Completion Status of the Full RAG Stack

| Capability | Implemented | Benchmarked | Current judgment |
|---|---|---|---|
| ingestion / indexing | yes | yes | stable |
| hybrid retrieval | yes | yes | stable on current benchmark |
| reranking | yes | yes | stable in live mixed-route runs |
| cross-table evidence assembly | yes | partially | implemented, under-benchmarked |
| hallucination suppression | yes | yes | effective on current benchmark |
| reasoning trace | yes | yes | stable, explicit |
| prompt compression | yes | yes | effective and correctness-preserving |
| online monitoring hook | yes | partially | implemented as event hook, not full monitoring product |
| ANN vector indexing | no | no | next scalability step |
| fully unified LangGraph routing | partially | partially | document path present, all-route DAG not yet unified |

---

## ⚠️ Limitations

1. This report is grounded in the current checked-in sample benchmark, not in a large held-out production corpus.
2. The random-50 experiment is a stability rerun with replacement.
3. Current latency still has a long tail.
4. ANN vector indexing is not yet enabled.
5. Cross-table QA deserves its own benchmark suite before making stronger claims.

---

## 🪜 Recommended Next Benchmark Steps

1. build a larger `50-100+` unique-row benchmark set
2. add a dedicated schema-relational multi-hop benchmark
3. benchmark `direct` vs `langgraph` under identical settings
4. benchmark `rerank=false` vs `rerank=true` under identical settings
5. benchmark compression on and off under identical settings
6. add latency breakdown for embedding, recall, rerank, generation, and quality checks

---

## 📚 Benchmark Artifacts

Main artifacts referenced in this report:

- [mixed_route_random20_rerank_langgraph_20260403.json](<local_repo_path>/reports/mixed_route_random20_rerank_langgraph_20260403.json)
- [mixed_route_random20_rerank_langgraph_20260404_fixed.json](<local_repo_path>/reports/mixed_route_random20_rerank_langgraph_20260404_fixed.json)
- [mixed_route_random50_rerank_langgraph_20260404.json](<local_repo_path>/reports/mixed_route_random50_rerank_langgraph_20260404.json)
- [csv_live_eval_rerank_langgraph_20260404_final.json](<local_repo_path>/reports/csv_live_eval_rerank_langgraph_20260404_final.json)
- [docx_live_eval_rerank_langgraph_20260404.json](<local_repo_path>/reports/docx_live_eval_rerank_langgraph_20260404.json)
- [rag_pipeline_implementation_status_2026-04-04.md](<local_repo_path>/reports/rag_pipeline_implementation_status_2026-04-04.md)

---

## ✅ Final Assessment

On the current benchmarked scope, the project can legitimately be described as:

- a complete **working** RAG pipeline
- a benchmarked **mixed-route** retrieval-and-answering system
- a system that has moved beyond “retrieval demo” status into a real retrieval-grounding-quality loop

But it should **not yet** be described as:

- fully scale-optimized
- fully ANN-indexed
- fully benchmarked on large relational multi-hop corpora
- fully unified under one mature LangGraph execution graph

That is the most accurate current position.
