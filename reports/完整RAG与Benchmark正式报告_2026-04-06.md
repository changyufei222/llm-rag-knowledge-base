# 完整RAG与Benchmark正式报告

## 📘 一、报告摘要

本报告面向“此前对项目几乎不了解”的听众，系统介绍以下两套项目及其关系：

- [`<local_path_removed>
- [`<local_path_removed>

如果用一句话概括：

- `llm-rag-knowledge-base` 负责“把知识库问答系统真正做出来”
- `llm-eval-benchmark` 负责“把这套系统系统化评测出来，并和 Direct Answering 做比较”

也就是说，这两个项目分别解决：

1. **怎么做一套可靠的 RAG 系统**
2. **怎么证明这套 RAG 系统有效、稳定、值得继续投入**

当前阶段，这两个项目已经形成了一个相对完整的闭环：

```mermaid
flowchart LR
    rag["llm-rag-knowledge-base<br/>RAG系统本体"]
    bench["llm-eval-benchmark<br/>Benchmark评测平台"]
    result["结果报告 / 对比分析 / 回归门禁"]

    rag --> bench
    bench --> result
    result --> rag
```

从目前已经完成的工作来看，这套方案的核心亮点是：

- 支持结构化数据与文档的混合检索
- 支持混合召回、重排、实体对齐增强
- 支持跨表证据拼装
- 支持多步骤推理链显式返回
- 支持 grounded answer、文档精确约束、低证据拒答
- 支持动态提示压缩，并已真实接入回答链
- 支持离线质量门禁与在线监控事件
- 已有真实 benchmark 结果，而不是只有“功能说明”

当前可以比较稳妥地说：

- 这不是一个停留在概念层的 RAG Demo
- 它已经形成了“系统本体 + 评测体系 + 回归门禁”的完整工程闭环

但也必须如实说明：

- 还没有建 pgvector ANN 向量索引（如 HNSW / IVFFlat）
- 跨表问答已实现，但专门的 relational benchmark 还不够充分
- LangGraph 路径存在，但还没有统一承接所有 route

---

## 🧭 二、项目简介

### 2.1 什么是 RAG

RAG（Retrieval-Augmented Generation，检索增强生成）可以理解为：

> 先去知识库里找证据，再基于证据生成答案，而不是完全依赖模型“凭记忆作答”。

它的价值在于：

- 降低幻觉
- 提高可追溯性
- 让回答可以绑定到真实来源
- 对私有知识、专业知识、最新知识更加友好

在这个项目里，RAG 不只是“向量检索 + LLM 回答”这么简单，而是被拆成了一条完整流水线：

1. 数据入库与索引
2. 路由与召回
3. 混合检索与重排
4. 跨表证据拼装
5. 多步骤推理链
6. grounded answer
7. 提示压缩
8. 质量门禁

### 2.2 `llm-rag-knowledge-base` 项目简介

[`llm-rag-knowledge-base`](<local_repo_path>) 是系统本体，核心目标是：

- 建立一个面向 FBTP / 蛋白相关知识的 RAG 问答系统
- 支持结构化记录、方法学文档和多源证据的统一问答
- 通过 CLI / API 暴露可复用能力

它更像“产品后端”和“知识问答引擎”。

### 2.3 `llm-eval-benchmark` 项目简介

[`llm-eval-benchmark`](<local_repo_path>) 是评测平台，核心目标是：

- 评估 RAG 方案是否真的优于 Direct Answering
- 用统一指标比较不同方法、提示、配置和结果产物
- 生成标准化 benchmark 报告

它更像“实验评测平台”和“质量证明体系”。

### 2.4 两个项目如何协同

```mermaid
flowchart TD
    data["知识数据 / 文档 / 结构化表"]
    rag["llm-rag-knowledge-base"]
    query["测试问题集"]
    bench["llm-eval-benchmark"]
    artifacts["报告、图表、对比结果、回归门禁"]

    data --> rag
    query --> bench
    rag --> bench
    bench --> artifacts
```

---

## ✨ 三、系统亮点

下面这些内容，是这套系统最值得介绍给听众的亮点。

### 3.1 亮点总览

| 亮点 | 说明 | 项目位置 |
|---|---|---|
| 混合数据统一问答 | 同时支持 `CSV / JSONL / DOCX / PDF / TXT / MD` | `llm-rag-knowledge-base` |
| 路由式问答 | 不同问题自动分流到结构化路径或文档路径 | `llm-rag-knowledge-base` |
| 混合召回 | semantic + keyword + entity alignment boost | `llm-rag-knowledge-base` |
| 重排能力 | 对 top-N 结果做更精细相关性排序 | `llm-rag-knowledge-base` |
| 跨表问答 | 可以基于主键/外键关系扩展 evidence | `llm-rag-knowledge-base` |
| 多步骤推理链 | `planner -> anchor_resolution -> worker_evidence_fetch -> solver_synthesis -> quality_checks` | `llm-rag-knowledge-base` |
| 幻觉抑制 | 低分拒答、grounded draft、精确术语约束 | `llm-rag-knowledge-base` |
| 动态提示压缩 | 只在 prompt 够长时压缩，并真实进入回答链 | `llm-rag-knowledge-base` |
| Benchmark 闭环 | RAG vs Direct 的真实对比评测 | `llm-eval-benchmark` |
| 自动报告产物 | 输出 `summary.json / comparison.csv / markdown / png` 等结果 | `llm-eval-benchmark` |

### 3.2 多步骤推理链亮点

这一点非常适合向听众强调，因为它能体现“不是黑盒一问一答”，而是把中间 reasoning 过程显式结构化了。

```mermaid
flowchart LR
    p["planner"]
    a["anchor_resolution"]
    w["worker_evidence_fetch"]
    s["solver_synthesis"]
    q["quality_checks"]

    p --> a --> w --> s --> q
```

这带来的好处是：

- 更容易调试
- 更容易暴露给 CLI / API
- 更容易做质量检查
- 更容易将来接入观测平台

### 3.3 提示压缩亮点

很多系统做“提示压缩”只是统计 token，实际上回答时并没有真正使用压缩后的 prompt。

这套系统现在已经做到：

- 先组装 solver prompt
- 再判断是否达到压缩阈值
- 压缩后真正送入回答模型
- 并追踪压缩是否影响证据保留

这点的工程含金量比“做了个压缩函数”要高很多。

---

## 🏗️ 四、系统架构与完整流程

### 4.1 RAG 系统架构

```mermaid
flowchart TD
    ingest["数据接入 / Ingest"]
    store["Postgres + pgvector"]
    route["路由分类"]
    retrieve["混合召回"]
    rerank["重排 + 实体优先级"]
    evidence["证据拼装"]
    reason["推理链 / Prompt压缩"]
    answer["答案生成"]
    quality["质量检查 / 门禁"]
    api["CLI / API 输出"]

    ingest --> store
    store --> route
    route --> retrieve
    retrieve --> rerank
    rerank --> evidence
    evidence --> reason
    reason --> answer
    answer --> quality
    quality --> api
```

### 4.2 从数据到回答的完整过程

| 阶段 | 做什么 | 目的 |
|---|---|---|
| 数据入库 | 解析文件、切块、embedding、upsert 到 pgvector | 让数据可检索 |
| 路由分类 | 判断当前问题更像结构化查询还是文档查询 | 减少错误检索 |
| 混合召回 | 向量检索 + 关键词检索 | 提高 recall |
| 重排 | 对 top-N 候选结果重新排序 | 提高 top-hit 质量 |
| 跨表证据拼装 | 从 anchor 扩展相关 raw rows / cards | 让答案基于更完整证据 |
| 推理链 | 显式记录 planning / anchor / evidence / synthesis / checks | 增强可解释性 |
| 提示压缩 | 在需要时压缩 prompt，保留关键 token | 降低时延和 token 开销 |
| 回答生成 | 基于上下文生成 grounded answer | 输出自然语言答案 |
| 质量门禁 | 检查人类可读实体名、证据对齐、推理链完整性等 | 防止错误结果上线 |

### 4.3 数据与执行流图

```mermaid
flowchart LR
    corpus["知识语料"]
    index["索引与存储"]
    query["用户问题"]
    recall["召回与重排"]
    synth["证据综合与生成"]
    gate["质量门禁"]
    bench["Benchmark平台"]

    corpus --> index
    query --> recall
    index --> recall
    recall --> synth
    synth --> gate
    gate --> bench
```

---

## 🧩 五、已完成模块

### 5.1 RAG 能力完成情况

| 能力 | 状态 | 说明 |
|---|---|---|
| 索引 / 入库 | 已完成 | 支持多种数据格式统一入库 |
| 混合召回 | 已完成 | `semantic + keyword` |
| 重排 | 已完成 | `FlagEmbedding reranker` |
| 实体对齐增强 | 已完成 | interaction/protein/pair name 多层加权 |
| 跨表证据拼装 | 已完成 | 基于 `primary_key / foreign_keys` 扩展证据 |
| 文档问答 | 已完成 | `docx/pdf/text` 路由和约束回答 |
| 多步骤推理链 | 已完成 | reasoning steps 可显式返回 |
| 提示压缩 | 已完成 | 自适应阈值 + 真正接入回答链 |
| 离线质量门禁 | 已完成 | quality gate script 已可跑通 |
| 在线监控事件 | 已完成 | Deepchecks 风格 event hook 已有 |

### 5.2 Benchmark 能力完成情况

| 能力 | 状态 | 说明 |
|---|---|---|
| RAG vs Direct 对比 | 已完成 | 支持直接比较两条路径 |
| RAGAS 指标评测 | 已完成 | 生成 `ragas_summary.*` 和细粒度明细 |
| promptfoo 入口 | 已完成 | 支持 prompt/system eval |
| 报告产物生成 | 已完成 | `summary / comparison / category_breakdown / png` |
| Local fallback 模式 | 已完成 | RAGAS 不可用时仍能本地评估 |

### 5.3 还不是终态的地方

| 项目 | 当前状态 | 影响 |
|---|---|---|
| ANN 向量索引 | 不在当前报告范围 | 当前报告不纳入 HNSW / IVFFlat 结果 |
| LangGraph 全路由统一 | 部分完成 | 当前 doc 路径更完整，structured 仍以 direct orchestrator 为主 |
| 跨表 benchmark | 部分完成 | 跨表问答已实现，但专门 benchmark 仍不足 |

---

## 🧪 六、Benchmark 设计与方法

### 6.1 为什么要做 benchmark

如果没有 benchmark，我们只能说：

- “系统看起来能用”
- “某几条问题答得还不错”

但无法回答这些更关键的问题：

- RAG 是否真的比 Direct 更好？
- 提示压缩是否伤害了正确性？
- rerank 是否真的有价值？
- 系统是否稳定，而不是偶尔答对？

所以 `llm-eval-benchmark` 的意义，不是“多做一个仓库”，而是给这个系统建立**可信的评估方法**。

### 6.2 Benchmark 平台流程

```mermaid
flowchart TD
    data["Benchmark数据集"]
    rag["RAG路径"]
    direct["Direct路径"]
    compare["统一比较层"]
    metrics["指标计算"]
    outputs["报告 / CSV / Markdown / PNG / JSONL"]

    data --> rag
    data --> direct
    rag --> compare
    direct --> compare
    compare --> metrics
    metrics --> outputs
```

### 6.3 当前 benchmark 数据集

#### `llm-rag-knowledge-base` 当前标准集

- 文件：[eval_template.jsonl](<local_repo_path>/data/eval_template.jsonl)
- 总量：`25`
- 组成：
  - `csv`：`12`
  - `docx`：`13`

#### `llm-eval-benchmark` 当前主评测集

- 文件：[fbtp_eval.jsonl](<local_repo_path>/data/fbtp_eval.jsonl)
- 总量：`24`
- 当前 category：
  - `ragppi`

### 6.4 当前主要评测指标

| 指标 | 含义 | 适用项目 |
|---|---|---|
| `faithfulness` | 回答是否忠于证据 | benchmark |
| `answer_relevancy` | 回答与问题是否相关 | benchmark |
| `context_precision` | 召回上下文是否精准 | benchmark |
| `answer_keyword_hit_rate` | 结果是否覆盖预期关键答案词 | ragkb live eval |
| `source_hit_rate` | 结果是否命中预期来源 | ragkb live eval |
| `latency_ms / elapsed_s` | 时延表现 | 两边都有 |
| `quality_passed_count` | 是否通过本地质量门禁 | ragkb |

### 6.5 指标流图

```mermaid
flowchart LR
    query["问题"]
    rag["RAG回答"]
    direct["Direct回答"]
    eval["指标层"]
    report["结果报告"]

    query --> rag
    query --> direct
    rag --> eval
    direct --> eval
    eval --> report
```

---

## 📊 七、结果展示

### 7.1 `llm-rag-knowledge-base`：固定 20 题修复前后对比

这组结果最适合向听众展示“项目不是只实现了功能，而是真的把效果做上去了”。

| 指标 | 修复前 | 修复后 | 变化 |
|---|---:|---:|---:|
| `samples` | 20 | 20 | 持平 |
| `quality_passed_count` | 20 | 20 | 持平 |
| `answer_keyword_hit_rate_avg` | `0.5167` | `1.0` | `+0.4833` |
| `source_hit_rate_avg` | `1.0` | `1.0` | 持平 |
| `avg_elapsed_s` | `18.6235` | `15.0055` | `-3.6180s` |

#### 图：修复前后核心指标对比

```mermaid
flowchart LR
    subgraph before["修复前"]
        b1["答案关键词命中率<br/>0.5167"]
        b2["来源命中率<br/>1.0"]
        b3["平均耗时<br/>18.6235s"]
    end
    subgraph after["修复后"]
        a1["答案关键词命中率<br/>1.0"]
        a2["来源命中率<br/>1.0"]
        a3["平均耗时<br/>15.0055s"]
    end
```

#### 分组结果

| 分组 | 修复前 | 修复后 |
|---|---:|---:|
| `csv` 平均关键词命中率 | `0.7` | `1.0` |
| `docx` 平均关键词命中率 | `0.3333` | `1.0` |

### 7.2 `llm-rag-knowledge-base`：随机 50 条 live rerun

注意：当前标准集只有 `25` 条，所以这次 `50` 条是**有放回抽样**，更像“稳定性复测”。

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

#### 图：随机 50 条 route 占比

```mermaid
flowchart LR
    total["随机50条样本"]
    doc["doc<br/>25条 / 50%"]
    inter["interaction-centered<br/>25条 / 50%"]

    total --> doc
    total --> inter
```

#### 图：随机 50 条延迟分布

```mermaid
flowchart LR
    l1["Min<br/>2.2s"]
    l2["P50<br/>17.51s"]
    l3["P90<br/>21.09s"]
    l4["P95<br/>22.19s"]
    l5["Max<br/>99.25s"]

    l1 --> l2 --> l3 --> l4 --> l5
```

#### 分组结果

| 分组 | 样本数 | 答案关键词命中率 | 来源命中率 | 平均耗时 |
|---|---:|---:|---:|---:|
| `csv` | 25 | `1.0` | `1.0` | `19.3092s` |
| `docx` | 25 | `1.0` | `1.0` | `7.3788s` |

### 7.3 `llm-eval-benchmark`：RAG vs Direct 结果

以下结果基于 `llm-eval-benchmark` 当前 `reports/latest` 下最新一轮已落盘产物，时间为 `2026-03-26`。

这是另一个非常关键的对外展示点，因为它回答了：

> “为什么不是直接问模型，而是要做 RAG？”

当前 `latest` benchmark 结果如下：

| 方法 | faithfulness | answer_relevancy | context_precision | latency_ms | prompt_tokens | completion_tokens |
|---|---:|---:|---:|---:|---:|---:|
| RAG | `0.8890` | `0.8455` | `0.9792` | `14337.2442` | `1241.1250` | `200.1250` |
| Direct | - | `0.7527` | - | `7073.4358` | `38.0833` | `73.8750` |

#### 图：RAG vs Direct 相关性对比

```mermaid
flowchart LR
    rag_rel["RAG<br/>answer_relevancy = 0.8455"]
    direct_rel["Direct<br/>answer_relevancy = 0.7527"]
```

#### 图：RAG vs Direct 延迟对比

```mermaid
flowchart LR
    rag_lat["RAG<br/>14337.2442 ms"]
    direct_lat["Direct<br/>7073.4358 ms"]
```

#### 图：RAG 指标画像

```mermaid
flowchart LR
    f["Faithfulness<br/>0.889"]
    r["Answer Relevancy<br/>0.8455"]
    c["Context Precision<br/>0.9792"]
```

### 7.4 benchmark 报告产物

`llm-eval-benchmark` 当前可生成的核心产物包括：

| 产物 | 作用 |
|---|---|
| `summary.json / summary.md` | 总结当前评测结果 |
| `comparison.csv / comparison.md` | 比较 RAG 与 Direct |
| `category_breakdown.csv / md` | 按 category 看细分表现 |
| `ragas_summary.*` | RAG 路径的 RAGAS 结果 |
| `direct_ragas_summary.*` | Direct 路径的对照结果 |
| `rag_answers.jsonl / direct_answers.jsonl` | 逐题答案产物 |

---

## 🔍 八、结果分析与评估

### 8.1 这套系统为什么值得继续做

从结果上看，最大的价值不是“能跑”，而是：

- **RAG 系统本体已经具备真实工程闭环**
- **Benchmark 系统已经能证明 RAG 的有效性**

这意味着这个项目已经过了“概念验证”的阶段，进入了：

- 可迭代优化
- 可持续评估
- 可面向真实应用演示

### 8.2 `llm-rag-knowledge-base` 的结果说明了什么

最有价值的信号是：

- 修复前 `source_hit_rate_avg = 1.0`
- 但 `answer_keyword_hit_rate_avg = 0.5167`

这说明早期问题不是“检索不到”，而是：

- 虽然召回对了
- 但答案生成没有把证据保留下来

修复后变成：

- `source_hit_rate_avg = 1.0`
- `answer_keyword_hit_rate_avg = 1.0`

这说明：

- 召回
- 提示压缩
- grounded answer
- 精确术语约束
- query pair name preservation

这几层已经成功对齐。

### 8.3 `llm-eval-benchmark` 的结果说明了什么

从 `RAG vs Direct` 对比看：

#### RAG 的优势

- `answer_relevancy` 更高：`0.8455 > 0.7527`
- `faithfulness` 可量化：`0.889`
- `context_precision` 很高：`0.9792`

这说明：

- RAG 的回答更贴问题
- 回答更依赖证据
- 检索上下文大体是干净的

#### RAG 的代价

- 延迟更高：`14337ms > 7073ms`
- token 开销更高：prompt token 从 `38` 上升到 `1241`

这也非常符合直觉：

- RAG 要先检索、拼装上下文、再生成
- Direct 只需要直接问模型

所以 benchmark 给出的不是“RAG 全面碾压”，而是更成熟的判断：

> RAG 换来了更好的相关性、忠实性和证据精度，但也带来了更高的时延和 token 成本。

### 8.4 结果最值得强调的三个结论

#### 结论 1：系统正确性已经明显提升

最直接的证据是：

- fixed 20 题从 `0.5167 -> 1.0`
- `csv` 从 `0.7 -> 1.0`
- `docx` 从 `0.3333 -> 1.0`

#### 结论 2：RAG 比 Direct 更适合专业知识问答

从 benchmark 角度：

- RAG 的 `answer_relevancy` 更高
- RAG 额外提供 `faithfulness / context_precision`

这说明它更适合需要可追溯、可解释的专业问答场景。

#### 结论 3：工程上已经形成“研发 + 评测 + 回归门禁”闭环

这是项目最成熟的部分。

你现在不是：

- 写一个系统
- 然后“感觉还不错”

而是：

- 有系统本体
- 有评测平台
- 有结果产物
- 有门禁脚本
- 有持续对比逻辑

这在工程实践上比单纯“做出功能”更有价值。

### 8.5 当前仍然存在的风险

#### 风险 1：标准评测集仍然偏小

- ragkb 主标准集：`25`
- benchmark 主数据集：`24`

所以当前结果很强，但还不能直接外推成“大规模生产分布已经完全验证”。

#### 风险 2：时延长尾还在

虽然平均值已经下降，但随机 50 条里仍有：

- `max = 99.25s`

这意味着：

- 冷启动
- 文档路径
- 外部模型调用

这些地方仍有长尾问题。

#### 风险 3：ANN 向量索引还没上

当前存储可用，但规模进一步放大后，检索层性能会先遇到瓶颈。

#### 风险 4：跨表问答 benchmark 还不够完整

跨表能力代码上已经成立，但 benchmark 还没有形成一套足够系统的 relational multi-hop 评测集。

---

## 🧾 九、最终结论

如果要面向一个此前完全不了解项目的人做总结，可以这样说：

> 我们现在已经完成了一套面向专业知识场景的 RAG 系统，以及一套与之配套的 benchmark 评测平台。  
> 前者负责把知识接入、检索、重排、推理、回答和质量控制真正做出来；  
> 后者负责系统化地比较 RAG 和 Direct 的表现，并输出正式报告。  
> 从当前结果看，RAG 系统在正确性、相关性和证据可靠性方面已经取得了明显进展，并且 benchmark 证明了它相较 Direct Answering 的优势。  
> 目前项目已经形成了“系统本体 + 评测体系 + 回归门禁”的完整闭环，但在大规模 benchmark、跨表 benchmark 和向量索引优化方面仍有下一步工作空间。

---

## 📎 十、关键文件与产物

### 10.1 项目入口

- [llm-rag-knowledge-base](<local_repo_path>)
- [llm-eval-benchmark](<local_repo_path>)

### 10.2 RAG 结果文件

- [mixed_route_random20_rerank_langgraph_20260403.json](<local_repo_path>/reports/mixed_route_random20_rerank_langgraph_20260403.json)
- [mixed_route_random20_rerank_langgraph_20260404_fixed.json](<local_repo_path>/reports/mixed_route_random20_rerank_langgraph_20260404_fixed.json)
- [mixed_route_random50_rerank_langgraph_20260404.json](<local_repo_path>/reports/mixed_route_random50_rerank_langgraph_20260404.json)
- [csv_live_eval_rerank_langgraph_20260404_final.json](<local_repo_path>/reports/csv_live_eval_rerank_langgraph_20260404_final.json)
- [docx_live_eval_rerank_langgraph_20260404.json](<local_repo_path>/reports/docx_live_eval_rerank_langgraph_20260404.json)

### 10.3 Benchmark 结果文件

- [summary.json](<local_repo_path>/reports/latest/summary.json)
- [comparison.csv](<local_repo_path>/reports/latest/comparison.csv)
- [category_breakdown.csv](<local_repo_path>/reports/latest/category_breakdown.csv)
- [ragas_summary.json](<local_repo_path>/reports/latest/ragas_summary.json)
- [direct_ragas_summary.json](<local_repo_path>/reports/latest/direct_ragas_summary.json)

### 10.4 补充说明文档

- [rag_pipeline_implementation_status_2026-04-04.md](<local_repo_path>/reports/rag_pipeline_implementation_status_2026-04-04.md)
- [rag_benchmark_report_2026-04-06.md](<local_repo_path>/reports/rag_benchmark_report_2026-04-06.md)
