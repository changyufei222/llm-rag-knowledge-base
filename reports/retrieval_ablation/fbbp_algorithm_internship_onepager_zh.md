# FBBP 算法实习项目一页版

## 项目总述

我把 FBBP 这套工作拆成三条算法线，形成一条完整的“领域检索增强与查询编译评测”项目链：

1. **Retrieval 算法线**：在 live pgvector 索引上比较 BM25 / dense / hybrid / rerank / topK，分析命中率、证据召回、answer faithfulness 和延迟权衡。
2. **Query Compiler 算法线**：用 MiniMind2 训练结构化查询编译器，把自然语言候选搜索请求编译成可执行 query plan，并比较 rule baseline、base model、LoRA 和 repair 后表现。
3. **Evaluation 算法线**：构造领域 benchmark，比较 RAG vs Direct、多模型、多 topK、多题型，并做稳定性与误差分析。

这三条线共同指向一个目标：

> 不是单纯做一个能跑的 RAG 系统，而是把 FBBP 做成一个有明确任务定义、可复现实验协议和可量化提升的算法项目。

## 1. Retrieval 线

我对 FBBP 的检索层做了分层诊断和版本化优化。先在现有 90,680 行 `rag_documents_bge_m3` live pgvector 索引上复跑 semantic/paraphrase interaction 查询，发现默认 dense/hybrid 的 source hit 只有 `0.5867`，说明存在真实的 interaction route bottleneck；即使修正路由后，oracle hybrid 的 chunk hit 仍低于 BM25，说明 live index 内的 within-layer ranking 也需要优化。

随后引入 `interaction_hybrid_v2` 作为新的 retrieval profile，在不重建数据库、不重新 ingest、不修改本体、也不覆盖旧 benchmark 的前提下，加入 guarded interaction routing、within-layer lexical-overlap ranking 和更大的候选池。结果显示：

| 场景 | BM25 chunk | dense chunk | hybrid chunk | 结论 |
|---|---:|---:|---:|---|
| 原始 semantic-abstract 150 | 0.4667 | 0.3933 | 0.6533 | hybrid 超过 BM25 和 dense |
| 后段 blind holdout 150 | 0.5600 | 0.4800 | 0.7000 | 优化可泛化到新样本 |

bootstrap 结果也支持这个结论，hybrid 相对 BM25/dense 的 chunk-hit 提升置信区间都不跨 0。

## 2. Query Compiler 线

我还训练了一个小模型查询编译器，把自然语言候选检索请求编译成可执行结构化 query plan。这个任务不是简单的 JSON 生成，而是要求模型输出的 plan 能被验证器执行，并且返回正确候选集合。

核心协议包括：

- 固定 train / dev / test_seen / test_hard 划分
- reserved true holdout
- no-hints 和 farther no-hints 评测族
- validator-backed execution
- repair / projection 使用情况追踪

最强对比结果是：

| 模型 | plan_valid_rate | slot_accuracy | result_overlap_at_k | used_repair_rate | used_projection_rate |
|---|---:|---:|---:|---:|---:|
| baseline_v23 | 1.0 | 0.8141 | 0.28 | - | - |
| lora_v23 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |

这条线的意义是：模型不只是“会输出合法格式”，而是能一次性编译出真正可执行、语义对齐的查询计划。

## 3. Evaluation 线

我把 FBBP RAG 的评测做成了正式 benchmark 协议，而不是临时跑分。

正式结果包括：

- **主表**：8 模型 × Direct/RAG × 固定 120 题
- **分类表**：`ragppi / doc-design / schema_tables`
- **附加表**：provider-native supplementary mode
- **topK 表**：`32 / 64 / 128`
- **稳定性表**：`DeepSeek-V3.2` vs `MiniMax-M2.7`，100 轮 clean RAG-only

主要结论是：

- 8 个模型在主表上都出现 `RAG > Direct` 的提升
- `doc/design` 和 `schema_tables` 是 RAG 收益最明显的题型
- `candidate_top_k` 并非越大越好，质量和延迟存在明显权衡
- clean 稳定性表显示 `MiniMax-M2.7` 质量更高，`DeepSeek-V3.2` 延迟更低

## 一句话方法论

> 我把 FBBP 做成了一个三层算法项目：检索层负责 evidence retrieval，查询编译层负责 structured plan generation，评测层负责 protocol-level verification。

## 简历版总述

- 搭建 FBBP 领域检索增强与查询编译算法实验平台，覆盖 retrieval、query compiler 和 evaluation 三条线。
- 在 live pgvector 索引上完成 BM25 / dense / hybrid / rerank / topK 检索消融，定位 interaction route bottleneck 并用版本化 retrieval profile 修复。
- 训练 MiniMind2 104M 小模型查询编译器，将自然语言候选检索请求映射为可执行结构化 query plan，并在 reserved true holdout 上达到 `slot_accuracy = 1.0`、`result_overlap_at_k = 1.0`。
- 构建正式 FBBP benchmark 协议，完成 8 模型 Direct/RAG 主表、分类表、topK 消融和 clean 稳定性表，系统分析系统增益、题型差异与时延权衡。

## 适合投算法实习的表述

> 我不是只做了一个 RAG 工程，而是把 FBBP 拆成了一个完整的算法实验体系：一条检索算法线、一条小模型查询编译线、一条正式评测协议线。每条线都能给出清楚的 baseline、对照组、指标和可量化提升。

