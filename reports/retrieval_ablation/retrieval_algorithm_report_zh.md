# FBBP 检索算法报告

## 结论摘要

这是一条只做检索层优化的 FBBP RAG 算法线。历史大 benchmark 保持冻结在 `baseline_v1`，新的优化单独作为 `interaction_hybrid_v2`。

核心结论是：

> 在现有 90,680 行的 FBBP pgvector 索引上，semantic/paraphrase 类型的 interaction 查询同时暴露了两个检索瓶颈：交互卡片路由错误，以及同层候选排序不足。`interaction_hybrid_v2` 通过 guarded interaction routing 和 within-layer lexical-overlap ranking 解决这两个问题，在不重建数据库、不重新 ingest、不修改本体、也不覆盖旧 benchmark 的前提下，把 live semantic-abstract 的 hybrid chunk hit 从 `0.2467` 提升到 `0.6533`，并在后段 blind holdout 上达到 `0.7000`。

## 版本冻结

| profile | 状态 | 用途 | 默认 |
|---|---|---|---|
| `baseline_v1` | 冻结版 | 复现历史昂贵 benchmark 和 pre-patch 诊断 | 是 |
| `interaction_hybrid_v2` | 优化版 | 只用于检索层算法实验 | 否 |

启用方式：

```powershell
python scripts\run_retrieval_ablation.py --retrieval-profile interaction_hybrid_v2
```

或：

```powershell
$env:RETRIEVAL_PROFILE='interaction_hybrid_v2'
```

边界约束：

- 历史 Direct vs RAG benchmark 结果仍应归于 `baseline_v1`。
- `interaction_hybrid_v2` 只作为 retrieval-only 优化，不应被写成重新跑了一版昂贵 LLM benchmark。
- 本次优化没有做数据库重建、ontology 修改或 re-ingest。

## 任务与指标

评测目标是 FBBP card evidence 的 semantic/paraphrase retrieval，重点是 interaction-centered evidence card。

| 指标 | 含义 |
|---|---|
| `source_hit_rate` | 是否命中预期 source 文件，如 `interaction_cards_v2.jsonl` |
| `chunk_hit_rate` | 是否命中预期 card/chunk |
| `answer_keyword_hit_rate` | extractive answer 是否包含目标标识词 |
| `answer_rate` | 是否成功生成非拒答结果 |
| `latency_ms` | 每条查询的检索延迟 |

主指标：

> `chunk_hit_rate`，因为这里测的是 evidence-card 召回，而不只是 source-level lookup。

## 方法

方法名可以写成：

> Guarded Interaction Routing with Within-Layer Hybrid Ranking.

它包含三部分：

| 组件 | 作用 | 保护条件 |
|---|---|---|
| guarded interaction route override | 把强 interaction 语义查询路由到 `interaction_card_v2` | 只有 `interaction evidence`、`interaction-centered`、`binder-target`、`target case`、`blocking-activity`、`inhibitory status` 等强模式才触发 |
| within-layer lexical-overlap priority | 在同层候选里重新排序 | 只使用检索后得到的 content-token overlap，不改索引 |
| 扩大候选池 | 最终 top-k 前先取至少 20 个候选 | 只在 `interaction_hybrid_v2` 启用 |

重要设计原则：

> 单独的 `affinity` 词并不足以强制 interaction route，必须和 `evidence`、`target` 或 `interaction` 等语义锚点共同出现。

## pre-patch 诊断

预期结果不是“dense 一定不行”，而是先证明问题主要在路由，其次才是排序。

现有索引：

| 项目 | 数值 |
|---|---|
| 表名 | `rag_documents_bge_m3` |
| 行数 | 90,680 |
| 访问方式 | WSL PostgreSQL，`PGHOST=127.0.0.1` |
| 是否重建数据库 | 否 |
| 是否重新 ingest | 否 |

pre-patch semantic-abstract 150 结果：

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

这说明：

- default dense/hybrid source hit 只有 `0.5867`，确实有 route bottleneck。
- repaired/oracle 路由把 source hit 恢复到约 `0.97-0.99`，说明问题不是 embedding 本身。
- 但 oracle hybrid 仍低于 BM25，说明只修 route 不够，还要修 live index 内的 within-layer ranking。

## 生产优化结果

### 原始 semantic-abstract 150

输出目录：

`reports/retrieval_ablation/semantic_abstract_150_after_prod_route_rank`

| variant | source hit | answer keyword hit | chunk hit | latency ms |
|---|---:|---:|---:|---:|
| bm25 | 0.9867 | 0.4344 | 0.4667 | 23.30 |
| dense | 0.9867 | 0.4533 | 0.3933 | 1504.81 |
| hybrid | 0.9867 | 0.6889 | 0.6533 | 956.03 |

相对 pre-patch default 的提升：

| variant | source hit before | source hit after | chunk hit before | chunk hit after |
|---|---:|---:|---:|---:|
| dense | 0.5867 | 0.9867 | 0.2400 | 0.3933 |
| hybrid | 0.5867 | 0.9867 | 0.2467 | 0.6533 |

### 后段 blind holdout 150

输出目录：

`reports/retrieval_ablation/semantic_abstract_blind_holdout_150_after_prod_route_rank`

holdout 构造：

| 属性 | 数值 |
|---|---|
| 样本数 | 150 |
| interaction rows | 100 |
| protein rows | 50 |
| duplicate question groups | 0 |
| explicit IDs in questions | 0 |
| interaction offset | 100 |
| protein offset | 50 |

holdout live 结果：

| variant | source hit | answer keyword hit | chunk hit | latency ms |
|---|---:|---:|---:|---:|
| bm25 | 0.9800 | 0.5789 | 0.5600 | 19.86 |
| dense | 0.9800 | 0.4978 | 0.4800 | 2168.93 |
| hybrid | 0.9800 | 0.6900 | 0.7000 | 865.08 |

这说明优化不是只在原诊断集上成立，在后段 holdout 上也成立。

## Bootstrap 置信区间

bootstrap 设置：

| 项目 | 数值 |
|---|---|
| resamples | 10,000 |
| seed | 20260519 |
| 单位 | per-query retrieval detail |
| 比较方式 | paired difference |

原始 semantic-abstract 150：

| comparison | metric | observed diff | 95% CI | P(diff > 0) |
|---|---|---:|---:|---:|
| hybrid - BM25 | chunk hit | +0.1867 | [0.08, 0.2867] | 0.9998 |
| hybrid - dense | chunk hit | +0.2600 | [0.1867, 0.3333] | 1.0000 |
| hybrid - BM25 | answer keyword hit | +0.2544 | [0.1822, 0.3267] | 1.0000 |
| hybrid - dense | answer keyword hit | +0.2356 | [0.1778, 0.2956] | 1.0000 |

后段 blind holdout 150：

| comparison | metric | observed diff | 95% CI | P(diff > 0) |
|---|---|---:|---:|---:|
| hybrid - BM25 | chunk hit | +0.1400 | [0.04, 0.24] | 0.9955 |
| hybrid - dense | chunk hit | +0.2200 | [0.1467, 0.2933] | 1.0000 |
| hybrid - BM25 | answer keyword hit | +0.1111 | [0.0422, 0.1822] | 0.9992 |
| hybrid - dense | answer keyword hit | +0.1922 | [0.1311, 0.2545] | 1.0000 |

结论：

> hybrid 的提升不是小样本均值波动，paired bootstrap 的置信区间没有跨 0。

## 结构化回归门

优化后的 retrieval profile 还检查了原有 structured release gates。

| dataset | bm25 source hit | dense source hit | hybrid source hit |
|---|---:|---:|---:|
| `formal_eval_pack.jsonl` | 1.0000 | 1.0000 | 1.0000 |
| `extended_eval_pack.jsonl` | 0.9933 | 0.9933 | 0.9933 |

这说明：

> semantic interaction 优化没有破坏原有 formal/extended 结构化检索门槛。

## 能证明什么，不能证明什么

可以证明：

- FBBP RAG 在 semantic/paraphrase interaction 查询上确实有检索弱点。
- 弱点主要分成 route 和 within-layer ranking 两层。
- `interaction_hybrid_v2` 能在 live 90,680 行 pgvector 索引上显著提升 chunk-level evidence retrieval。
- 提升在后段 holdout 上也成立。
- 原有昂贵 benchmark 可以继续冻结，不必重跑。

不能过度声称：

- 不能证明 dense 在所有场景都比 BM25 强。
- 不能把这次优化写成重新跑了一版完整大 benchmark。
- 不能外推成开放域通用 RAG 结论。
- 不能把 retrieval-only 结果当成完整 answer-generation 改善。

建议写法：

> 这是一个面向 FBBP interaction-card evidence retrieval 的领域检索路由与排序优化。

不要写成：

> 我们彻底解决了通用 RAG 检索问题。

## 论文可直接使用的方法段

我们对 FBBP RAG 系统进行了 retrieval-only 错误分析，使用的是现有 90,680 行的 `rag_documents_bge_m3` pgvector 索引。为了避免检索变化和数据库构建混淆，我们没有重建数据库、没有重新 ingest 文档、也没有修改本体。我们先在 semantic-abstract interaction 查询上比较了 BM25、dense 和 hybrid 检索。pre-patch 结果表明，dense 和 hybrid 的主要问题首先是 interaction-card 路由错误：default dense/hybrid 的 source hit 仅为 0.5867，而 repaired/oracle 路由可将 source hit 恢复到约 0.97-0.99。然而，即使在 oracle 路由下，hybrid 的 chunk hit 仍低于 BM25，说明同层排序也需要进一步优化。

因此，我们引入了一个版本化检索 profile `interaction_hybrid_v2`，它包含 guarded interaction routing、within-layer lexical-overlap hybrid ranking，以及更大的候选池。路由覆盖仅在强 interaction-evidence 语义下触发，单独的 `affinity` 不会自动触发 interaction route。历史 benchmark 行为则保持在 `baseline_v1` 中冻结。

## 论文可直接使用的结果段

在原始 150 条 semantic-abstract diagnostic set 上，`interaction_hybrid_v2` 将 hybrid chunk hit 从 0.2467 提升到 0.6533，并将 dense/hybrid source hit 从 0.5867 恢复到 0.9867。优化后 hybrid 在 chunk-level retrieval 上优于 BM25 和 dense，其中 BM25 为 0.4667，dense 为 0.3933，hybrid 为 0.6533。在一个后段 150 条 holdout 上，hybrid 的 chunk hit 达到 0.7000，而 BM25 和 dense 分别为 0.5600 和 0.4800。基于 10,000 次 paired bootstrap 的置信区间表明，hybrid 相对 BM25 的 chunk-hit 提升在原始诊断集上为 +0.1867，95% CI [0.08, 0.2867]，在 holdout 上为 +0.1400，95% CI [0.04, 0.24]，均未跨 0。

## 简历表述

- 为 FBBP RAG 设计了 retrieval-only ablation 协议，在 live 90,680 行 pgvector 索引上比较 BM25、dense 与 hybrid 的 semantic/paraphrase interaction evidence retrieval。
- 定位出两级检索故障：interaction 查询首先被错误路由到错误证据层，其次在路由修正后还存在同层排序不足。
- 实现了版本化优化 profile `interaction_hybrid_v2`，包含 guarded routing 和 within-layer hybrid ranking，同时保持历史 benchmark 行为在 `baseline_v1` 下冻结。
- 将 live hybrid chunk-level evidence retrieval 从 0.2467 提升到 0.6533，并在后段 holdout 上达到 0.7000。
- 使用 paired bootstrap confidence intervals 和回归门验证了优化有效性，同时没有重建数据库、重新 ingest 或重跑昂贵大 benchmark。

## 面试解释

短版：

> 我发现 FBBP 的 RAG 不是整体都弱，而是在 semantic interaction 查询上存在局部检索缺陷。问题先是路由错层，修完路由后还要修同层排序。我把旧 benchmark 冻结在 `baseline_v1`，再单独做了 `interaction_hybrid_v2` 作为 retrieval-only 优化。在 live FBBP pgvector 索引上，hybrid chunk hit 从 0.2467 提升到 0.6533，并且在 holdout 上保持到 0.7000，bootstrap 置信区间也没有跨 0。

如果别人问“这是不是说明原来的 RAG 很差？”：

> 不是整体很差，而是对 semantic/paraphrase interaction-card 查询存在明确的检索弱点。structured benchmark 仍然稳定，但 semantic 查询暴露了 route 和 ranking 的 gap。我把它作为失败分析来处理，而不是掩盖掉，然后用版本化 profile 把修复和旧基线分开。

## 文件索引

| 文件 | 作用 |
|---|---|
| `src/ragkb/config.py` | 定义 `retrieval_profile`，默认值是 `baseline_v1` |
| `src/ragkb/retrieval/retriever.py` | 实现 `interaction_hybrid_v2` 的 guarded route 和 ranking |
| `scripts/run_retrieval_ablation.py` | 支持 `--retrieval-profile` 并记录 profile 到结果文件 |
| `scripts/bootstrap_retrieval_ablation_ci.py` | 对 retrieval 结果做 bootstrap 置信区间 |
| `scripts/build_semantic_hard_eval_pack.py` | 支持 offset 生成 blind holdout |
| `reports/retrieval_ablation/retrieval_profile_versioning.md` | 版本冻结说明 |
| `reports/retrieval_ablation/semantic_hard_diagnostic_report.md` | 详细诊断报告 |

