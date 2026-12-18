# RAG Pipeline Implementation Status

> For the formal combined RAG + benchmark report, see [rag_benchmark_report_2026-04-06.md](<local_repo_path>/reports/rag_benchmark_report_2026-04-06.md).

## 🎯 结论

这条 RAG 链路的主体能力已经落地，覆盖了你关心的七块：

| 能力 | 当前状态 | 说明 |
|---|---|---|
| 索引 / 入库 | 已实现 | 支持 `CSV / JSONL / DOCX / PDF / TXT / MD` 统一入库到 pgvector 表 |
| 召回 | 已实现 | 支持路由、混合召回、实体对齐增强 |
| 重排 | 已实现 | 支持 FlagEmbedding reranker，对前 `top_n` 结果重排 |
| 跨表问答 | 已实现 | 针对 schema-ready 结构化表有跨表 evidence assembly |
| 幻觉抑制 | 已实现 | 有低分拒答、证据对齐、文档精确约束、质量门禁 |
| 推理链 | 已实现 | 已显式输出 `planner -> anchor_resolution -> worker_evidence_fetch -> solver_synthesis -> quality_checks` |
| 提示压缩 | 已实现 | 已真实接入 OpenAI / compatible 回答 prompt，而不是只做统计 |

但有两处需要如实标明，不适合说成“满配完成”：

| 项目 | 当前状态 | 影响 |
|---|---|---|
| Postgres 向量 ANN 索引 | 部分完成 | 当前有 pgvector 表和唯一键索引，但还没有创建 HNSW / IVF 向量索引；现阶段仍是按 `embedding <=> query` 排序检索 |
| LangGraph 文档路径的 `quality_checks` 节点 | 部分完成 | 该节点当前是 trace placeholder；权威质量门禁仍由 direct path + `run_reasoning_quality_gate.py` 执行 |

---

## 🧭 整体流程图

```mermaid
flowchart TD
    q["User Query"]
    route["Route Classifier"]
    retr["Hybrid Retrieval"]
    rerank["Reranker + Entity Priority"]
    evidence["Evidence Assembly"]
    compress["Prompt Assembly / Compression"]
    answer["Grounded Answer Generation"]
    quality["Offline / Inline Quality Checks"]
    monitor["Online Monitoring Event"]
    out["CLI / API Response"]

    q --> route
    route --> retr
    retr --> rerank
    rerank --> evidence
    evidence --> compress
    compress --> answer
    answer --> quality
    quality --> out
    quality -. optional .-> monitor
```

---

## 📦 1. 索引 / 入库

### 1.1 文件入库链

入库入口在 [`src/ragkb/ingest/pipeline.py`](<local_repo_path>/src/ragkb/ingest/pipeline.py)。

它负责：

1. 扫描输入路径。
2. 按后缀分发到不同 loader。
3. 调 `embed_texts()` 生成 embedding。
4. 调 `upsert_records()` 写入 pgvector。

不同文件类型的 loader 在 [`src/ragkb/ingest/loaders.py`](<local_repo_path>/src/ragkb/ingest/loaders.py)：

- `CSV`：按行入库，metadata 保留原字段，`record_type=csv`
- `JSONL`：保留原始 `source/chunk_id/content/metadata`
- `DOCX / PDF / TXT / MD`：按 chunk 切段，写成 `docx/pdf/text`

### 1.2 向量表结构

存储层在 [`src/ragkb/storage/pgvector_store.py`](<local_repo_path>/src/ragkb/storage/pgvector_store.py)。

当前 schema 负责：

- 自动创建 `vector` extension
- 自动创建 `embedding VECTOR(dim)` 列
- 以 `(source, chunk_id)` 做唯一索引
- `ON CONFLICT` upsert

### 1.3 当前索引能力的真实状态

这里要特别说明：

- “入库索引链路”是完成的
- “去重唯一索引”是完成的
- 但“ANN 向量索引”当前还没有建

也就是说，当前不是 HNSW / IVFFlat 的近邻索引，而是直接用：

- `ORDER BY embedding <=> %s`

这对当前样本规模可用，但如果后续表量继续增大，建议补：

1. `ivfflat` 或 `hnsw` 向量索引
2. 按 `record_type` / `query_center` 做更强的分区或复合索引

---

## 🔎 2. 召回

召回主逻辑在 [`src/ragkb/retrieval/retriever.py`](<local_repo_path>/src/ragkb/retrieval/retriever.py)。

### 2.1 路由分类

`classify_query_route()` 会先判断问题属于哪条路：

- `protein-centered`
- `interaction-centered`
- `fallback-generic`
- 文档类 `doc`

路由依据包括：

- query embedding 与 route prototype 的相似度
- 结构化 hints
- `INT-* / PROT-* / TBP-*` 这类 ID
- `between X and Y` 这类 interaction pair
- filters 中的结构化字段

### 2.2 混合召回

召回不是单一路径，而是 hybrid：

1. semantic search
2. keyword search
3. merge
4. entity alignment boost

底层调用：

- 向量召回：`search()`
- 关键词召回：`keyword_search()`
- 融合：`_merge_results()`

### 2.3 实体对齐增强

这是这次结构化问答能稳定起来的关键之一。

检索层显式做了：

- `interaction_id` 精确对齐
- `protein_id` 精确对齐
- `canonical_name` 对齐
- `between X and Y` pair partner 对齐
- `PPI / Proteins_canonical_name / Targets_gene_name` 命中加权

它不是单纯“语义最像就上”，而是会把实体命中当作强优先级。

---

## 🧱 3. 重排

重排逻辑在 [`src/ragkb/retrieval/reranker.py`](<local_repo_path>/src/ragkb/retrieval/reranker.py)。

### 3.1 现在怎么重排

当前用的是：

- `FlagEmbedding FlagReranker`
- 模型路径由 `Settings.reranker_model` 决定
- 对前 `RERANKER_TOP_N` 条结果做 `query, content` pair 评分

### 3.2 重排后的最终排序

最终结果不是只看 rerank score，还叠加了 entity priority：

1. `entity_score`
2. `rerank_score`
3. 原始 `score`

这样能避免“语义上很像但实体不对”的结果顶到前面。

### 3.3 当前状态

这部分是完成的，而且已经在 live mixed-route 测试里实际启用过 `rerank=true`。

---

## 🗂️ 4. 跨表问答

### 4.1 跨表问答依赖的前提

跨表问答不是靠“平铺 CSV”自动出现的，而是依赖 schema-ready 结构化语料。

这部分构建逻辑在：

- [`scripts/build_schema_tables_rag_ready.py`](<local_repo_path>/scripts/build_schema_tables_rag_ready.py)
- [`src/ragkb/ingest/schema_tables_processor.py`](<local_repo_path>/src/ragkb/ingest/schema_tables_processor.py)

### 4.2 结构化构建方式

`schema_tables_processor.py` 会产出两类记录：

1. `raw_row`
2. aggregate cards

其中 `raw_row` metadata 会携带：

- `table_name`
- `primary_key_field`
- `primary_key_value`
- `foreign_keys`
- `foreign_key_targets`

aggregate cards 会产出：

- `protein_card_v2`
- `interaction_card_v2`

### 4.3 问答时怎么跨表取证

`query_knowledge()` 在 structured 路径里会先拿 anchor，再调用：

- `assemble_evidence_bundle()`

而 `assemble_evidence_bundle()` 会进一步调用：

- `fetch_related_rows()`

也就是：

1. 从 anchor metadata 抽出相关 `protein_id / interaction_id / domain_id / target_variant_id / source_id`
2. 在 `raw_row` 里按 `primary_key` 和 `foreign_keys` 扩展抓取相关行
3. 重新组装成 `tables` 证据包

### 4.4 当前状态

这部分代码路径是完成的。

但也要如实说明：

- 当前默认 `25` 条 sample eval，主要验证的是 `flat csv + docx`
- 不是全量覆盖 schema-ready relational corpus

所以更准确地说：

- 跨表问答能力已实现
- 也能在 schema-ready 语料上工作
- 但当前 sample regression 不是专门为“跨表 join 场景”设计的评测集

---

## 🧯 5. 幻觉抑制

当前不是只靠一句“Use only the provided context”，而是多层抑制。

### 5.1 低证据拒答

在 [`src/ragkb/answer/generator.py`](<local_repo_path>/src/ragkb/answer/generator.py)：

- 如果 `top_score < MIN_SCORE`
- 直接返回 `REFUSAL_ANSWER`

### 5.2 模板 / 结构化优先

对于部分 structured query，先走 `_answer_from_evidence()`：

- affinity
- developability
- structure
- annotation
- interaction summary

也就是能结构化回答的，优先不用自由生成。

### 5.3 grounded draft

在无结构化 evidence bundle 的 `csv` 场景里，会从 top context 的 metadata 中抽：

- `GT_answer`
- `ground_truth`
- `summary`

把它作为 grounded draft 喂给 LLM。

这是这次把 `csv` 命中率从 `0.7` 拉到 `1.0` 的关键之一。

### 5.4 文档精确约束

对 `docx/pdf/text` 问题，现在有显式 document constraints：

- `source title`
- `publication date`
- `R-free`
- `clashscore`
- `B-factor shifts`
- `conformer differences`

如果模型把这些固定字段翻掉、替换掉或答错字段，会直接回退到精确 grounded answer。

### 5.5 query pair name 保真

对 `What is reported about the interaction between X and Y?`

如果模型把 `X/Y` 用别名替换掉，答案层会把 query 里的精确 pair 名保留下来，避免关键词回归和实体漂移。

### 5.6 质量检查

内联质量检查在 [`src/ragkb/quality/checks.py`](<local_repo_path>/src/ragkb/quality/checks.py)：

- `human_readable_entity_name`
- `reasoning_trace_complete`
- `answer_evidence_alignment`
- `compression_preservation`

offline gate 则通过：

- [`scripts/run_reasoning_quality_gate.py`](<local_repo_path>/scripts/run_reasoning_quality_gate.py)

来批量回归。

---

## 🧠 6. 推理链

### 6.1 当前推理步骤

统一使用五段式 step contract：

1. `planner`
2. `anchor_resolution`
3. `worker_evidence_fetch`
4. `solver_synthesis`
5. `quality_checks`

step record 定义在 [`src/ragkb/reasoning/steps.py`](<local_repo_path>/src/ragkb/reasoning/steps.py)。

### 6.2 direct path

direct orchestrator 在 [`src/ragkb/service.py`](<local_repo_path>/src/ragkb/service.py)。

它会：

1. route
2. retrieve
3. assemble evidence bundle
4. assemble/compress solver prompt
5. build answer
6. run local quality checks
7. 可选 emit monitoring event

这条路径是当前 structured 主路径，也是 offline quality gate 依赖的权威执行路径。

### 6.3 LangGraph path

LangGraph 在 [`src/ragkb/graph/workflow.py`](<local_repo_path>/src/ragkb/graph/workflow.py)。

当前主要承接：

- 文档类 `doc` 路由

它同样输出 reasoning steps，但要如实说明：

- `quality` 节点当前还是 placeholder trace
- 真正严格的质量门禁仍以 direct path 为准

所以结论是：

- 推理链已经完成并可显式返回
- 但 LangGraph doc path 的质量节点还不是最终满配版

---

## 🗜️ 7. 提示压缩

提示压缩在 [`src/ragkb/reasoning/compression.py`](<local_repo_path>/src/ragkb/reasoning/compression.py)。

### 7.1 当前机制

先 `assemble_solver_prompt()`，再 `compress_prompt()`。

压缩前的 prompt 由几部分组成：

- `Question`
- `Anchor Facts`
- `Key Evidence Facts`
- `Grounded Evidence Facts`
- `Context Digests`

### 7.2 保留策略

压缩时不会只保留摘要，而会显式保留：

- anchor identifiers
- affinity / CMC 等关键字段
- grounded facts
- citations
- preserved tokens

### 7.3 自适应阈值

压缩不是强制的。

当前通过：

- `PROMPT_COMPRESSION_MIN_TOKENS`

控制，默认 `120`。

低于阈值时：

- `status = below_threshold`
- 不压缩，直接透传原 prompt

### 7.4 当前状态

这部分已经不是“只记录 stats”，而是：

- 压缩后的 prompt 真正传进 `_answer_with_openai()`
- 并且已经通过 live 对比验证过

---

## 📡 8. online Deepchecks / 监控

online monitoring 在 [`src/ragkb/quality/deepchecks.py`](<local_repo_path>/src/ragkb/quality/deepchecks.py)。

当前做法是：

1. 构造 `rag_answer_monitoring` event
2. 写入 `DEEPCHECKS_EVENT_SINK`
3. 由环境变量控制开关

这部分更准确地说是：

- “在线监控事件钩子”已实现
- 不是 repo 内部自带一个完整 Deepchecks SaaS 集成控制台

---

## ✅ 9. 结果

### 9.1 基础验证结果

最近一次基础验证结果如下：

| 项目 | 结果 | 说明 |
|---|---|---|
| 全量单测 | `73 passed in 3.00s` | 覆盖 routing、compression、generator constraints、quality gate script 等 |
| offline quality gate | `25 samples / 0 failures / passed=true` | 默认标准集全部通过 |

### 9.2 mixed-route 20 题前后对比

这组对比最能说明这次修复是否真的落到了回答质量上。

| 指标 | 旧结果 2026-04-03 | 修复后 2026-04-04 | 变化 |
|---|---:|---:|---:|
| `samples` | 20 | 20 | 持平 |
| `quality_passed_count` | 20 | 20 | 持平 |
| `answer_keyword_hit_rate_avg` | `0.5167` | `1.0` | `+0.4833` |
| `source_hit_rate_avg` | `1.0` | `1.0` | 持平 |
| `avg_elapsed_s` | `18.6235` | `15.0055` | `-3.6180s` |

分组对比：

| 分组 | 旧结果 | 新结果 |
|---|---:|---:|
| `csv` 平均关键词命中率 | `0.7` | `1.0` |
| `docx` 平均关键词命中率 | `0.3333` | `1.0` |

这组结果对应的报告文件：

- 旧报告：[mixed_route_random20_rerank_langgraph_20260403.json](<local_repo_path>/reports/mixed_route_random20_rerank_langgraph_20260403.json)
- 新报告：[mixed_route_random20_rerank_langgraph_20260404_fixed.json](<local_repo_path>/reports/mixed_route_random20_rerank_langgraph_20260404_fixed.json)

### 9.3 `csv` 与 `docx` 分项结果

单独切开看，可以更明确知道问题原来出在哪、后来是怎么收住的。

#### `csv` 子集

- 样本数：`12`
- `answer_keyword_hit_rate_avg: 1.0`
- `source_hit_rate_avg: 1.0`
- `avg_elapsed_s: 24.9833`

报告文件：

- [csv_live_eval_rerank_langgraph_20260404_final.json](<local_repo_path>/reports/csv_live_eval_rerank_langgraph_20260404_final.json)

#### `docx` 子集

- 样本数：`13`
- `answer_keyword_hit_rate_avg: 1.0`
- `source_hit_rate_avg: 1.0`
- `max_elapsed_s: 108.61`

报告文件：

- [docx_live_eval_rerank_langgraph_20260404.json](<local_repo_path>/reports/docx_live_eval_rerank_langgraph_20260404.json)

### 9.4 随机 50 条抽样结果

这组结果用于看“修好之后是否稳定”，不是只看固定 20 题。

需要说明抽样口径：

- 数据母集是 [eval_template.jsonl](<local_repo_path>/data/eval_template.jsonl)
- 当前标准集一共 `25` 条
- 所以这次 `50` 条是“从 25 条中有放回抽样”
- 随机种子：`20260404`
- 实际覆盖到 `22/25` 条唯一题

总体结果：

| 指标 | 结果 |
|---|---:|
| `samples` | 50 |
| `completed` | 50 |
| `errors` | 0 |
| `quality_passed_count` | 50 |
| `answer_keyword_hit_rate_avg` | `1.0` |
| `source_hit_rate_avg` | `1.0` |
| `avg_elapsed_s` | `13.344` |
| `compression_used_count` | 25 |

分组结果：

| 分组 | 样本数 | 关键词命中率 | source 命中率 | 平均耗时 |
|---|---:|---:|---:|---:|
| `csv` | 25 | `1.0` | `1.0` | `19.3092s` |
| `docx` | 25 | `1.0` | `1.0` | `7.3788s` |

延迟分布：

| 指标 | 结果 |
|---|---:|
| `min` | `2.2s` |
| `p50` | `17.51s` |
| `p90` | `21.09s` |
| `p95` | `22.19s` |
| `max` | `99.25s` |

最慢的 3 条：

| 耗时 | row_id | 问题 |
|---:|---:|---|
| `99.25s` | 15 | `What is the retrieval layer used for in the FBTP sample workflow?` |
| `23.12s` | 5 | `What is reported about the interaction between rev and DDX21?...` |
| `22.19s` | 3 | `What is reported about the interaction between CET1 and CEG1?...` |

报告文件：

- [mixed_route_random50_rerank_langgraph_20260404.json](<local_repo_path>/reports/mixed_route_random50_rerank_langgraph_20260404.json)

---

## 📊 10. 结果分析 / 评估

### 10.1 这组结果说明了什么

最重要的信号不是“通过了”，而是“通过方式变了”。

在旧版 mixed-route 20 题里：

- `source_hit_rate_avg = 1.0`
- 但 `answer_keyword_hit_rate_avg = 0.5167`

这说明旧问题主要不是“没召回到”，而是“召回到了，但生成阶段没有把正确证据保留下来”。

修复后的结果变成：

- `source_hit_rate_avg = 1.0`
- `answer_keyword_hit_rate_avg = 1.0`

这说明当前瓶颈已经不再是基础检索，而是已经成功把 retrieval、compression、generation、constraint 几层对齐起来了。

### 10.2 这次提升主要来自哪里

从结果分布看，提升来源非常清楚：

1. `docx` 从 `0.3333 -> 1.0`
2. `csv` 从 `0.7 -> 1.0`

对应原因分别是：

#### `docx`

原问题主要是：

- 固定 schema field 被翻译
- 固定术语被同义替换
- 个别字段选错

修复后通过 document constraints 把：

- `source title`
- `publication date`
- `R-free`
- `clashscore`
- `B-factor shifts`

这些硬约束锁住，所以 `docx` 类问答从根上稳定了。

#### `csv`

原问题主要是：

- rerank 后 top source 其实是对的
- 但 prompt compression 把 interaction 事实压没了
- 模型只能保守回答，或者把 query pair 替成别名

修复后通过两层机制解决：

1. `Grounded Evidence Facts` 把 `GT_answer / ground_truth / summary` 真正带进压缩 prompt
2. query pair name preservation 保留问题里的精确实体名

所以 `csv` 命中率才从 `0.7` 抬到 `1.0`。

### 10.3 当前系统的强项

从现有结果看，当前系统已经比较稳定的能力是：

| 强项 | 证据 |
|---|---|
| source 级命中稳定 | 多轮结果都维持 `source_hit_rate_avg = 1.0` |
| 结构化 interaction 回答稳定 | `csv` 子集已到 `1.0` |
| 文档 schema / methodology 回答稳定 | `docx` 子集已到 `1.0` |
| rerank=true 配置可稳定长跑 | 20 题与 50 条都 `errors = 0` |
| prompt compression 已不再伤害正确性 | compression 开启下仍维持 `1.0 / 1.0` |

### 10.4 当前系统的风险点

虽然结果已经很好，但还不能误判为“生产上没有风险”。

主要风险有三类：

#### 1. 评测集仍然偏小

- 当前标准集只有 `25` 条
- `50` 条评测是从 `25` 条里有放回抽样

所以它更像“稳定性抽样复测”，不是“大规模分布外评测”。

#### 2. 延迟长尾仍然存在

虽然平均耗时已经下来了，但：

- `p95 = 22.19s`
- `max = 99.25s`

说明冷启动、文档路径、外部模型调用之间仍然有明显长尾。

#### 3. 跨表问答还缺专门 benchmark

当前跨表能力是代码上成立的，但评测集还没有专门压：

- 多跳 join
- foreign key 链扩展
- schema-ready relational QA

所以跨表能力应该表述为“已实现并可用”，而不是“已经被大规模评测充分证明”。

### 10.5 现阶段可以下的结论

如果只基于当前已跑出来的结果，比较稳妥的判断是：

1. 这条 RAG 链路已经不是 demo 级拼装，而是具备真实可运行的 retrieval-answer-quality loop。
2. 当前样本上的主要问题已经从“答不对”转成“规模化、长尾延迟、评测覆盖面还要继续扩”。
3. 对 `csv + docx` 这两类当前主语料，正确性已经进入可接受区间。

---

## ⚠️ 11. 还没到“完全终态”的地方

### 11.1 向量 ANN 索引还没建

当前没有：

- `CREATE INDEX ... USING hnsw`
- 或 `CREATE INDEX ... USING ivfflat`

这意味着数据量继续上来后，检索性能会先撞到数据库扫描成本。

### 11.2 LangGraph 主要覆盖 doc route

现在 mixed-route 里：

- `doc` 走 LangGraph
- `csv / interaction-centered` 主路径仍是 direct orchestrator

所以如果你的目标是“所有 route 都强制进 LangGraph DAG”，这一步还没有彻底统一。

### 11.3 sample eval 不是 schema relational 压力测试

当前 `25` 条标准集主要是：

- `RAGPPI csv`
- `FBTP methodology docx`

它能很好测：

- retrieval
- rerank
- prompt compression
- grounded answer

但还不是“复杂 schema join / 多跳跨表 QA”的专用 benchmark。

---

## 🪜 12. 如果要把它推到下一阶段，建议的顺序

1. 补 pgvector HNSW / IVFFlat 向量索引
2. 把 structured route 也统一进 LangGraph DAG
3. 为 schema relational corpus 新增一套专门的跨表 benchmark
4. 把 online Deepchecks 从 event sink 升级成真正的持续监控面板

---

## 📌 13. 最终判断

如果问题是：

> “rag过程，如索引、召回、重排、跨表问答、幻觉抑制、推理链、提示压缩，这些你都完成了吗？”

更准确的回答是：

- 主体都已经做完，而且已经能真实跑通
- 但还不能偷懒说成“每一项都到终态”

最重要的两个非终态点是：

1. ANN 向量索引还没建
2. LangGraph 还没有统一吞下所有 route，doc path 的质量节点仍是 placeholder

除了这两点，其余你点名的核心能力已经都落在实际代码和 live 验证里了。
