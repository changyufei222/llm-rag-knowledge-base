# Schema Tables Live RAG 处理、导入与 Smoke Test 说明

## 结论摘要

这次工作已经完成三件核心事情：

1. 把 `schema_tables/` 的真实数据从“分表 CSV”重组成更适合问答检索的三层产物，而不是做传统中文分词。
2. 把三层产物完整导入 live RAG 表 `rag_documents_bge_m3`。
3. 完成了 CLI 与 API 两条 live 查询链路的 smoke test。

最终结果如下：

| 指标 | 结果 |
|---|---:|
| 原始分表数量 | 31 |
| 原始行级记录 `raw_records.jsonl` | 86564 |
| `protein_cards.jsonl` | 1996 |
| `interaction_cards.jsonl` | 1996 |
| 关系审计识别出的表间关系 | 15 |
| live 表 `rag_documents_bge_m3` 最终总行数 | 90556 |
| live 表 `distinct source` | 33 |

其中 `90556 = 86564 + 1996 + 1996`，说明三层索引都已经进入 live RAG。

## 处理思路

本次不是把 `schema_tables/` 做“传统中文分词”，而是把结构化表数据做成适合检索和问答的文本索引层。

```mermaid
flowchart LR
    accTitle: Schema Tables To Live RAG Flow
    accDescr: The flow starts from normalized schema tables, generates raw row records plus protein and interaction cards, then ingests all three layers into the live RAG table and verifies CLI and API query paths.

    a["schema_tables CSVs"]
    b["字段标准化\n空值 / 布尔 / NaN 处理"]
    c["主外键审计\nfk_report.json"]
    d["原始分表索引\nraw_records.jsonl"]
    e["蛋白聚合卡片\nprotein_cards.jsonl"]
    f["interaction 聚合卡片\ninteraction_cards.jsonl"]
    g["live RAG\nrag_documents_bge_m3"]
    h["CLI smoke test"]
    i["API smoke test"]

    a --> b
    b --> c
    c --> d
    c --> e
    c --> f
    d --> g
    e --> g
    f --> g
    g --> h
    g --> i
```

核心原则是“按查询路径重组”：

- 原始分表索引：保留每张表每行一条，便于精确追溯和审计。
- 面向问答的聚合卡片：以 `protein_id` 或 `interaction_id` 为中心把相关表拼成一条检索卡片，降低跨表拼答案的难度。

这对应的真实查询路径包括：

- “某 protein 有什么 interaction？”
- “这个 interaction 的 affinity 是多少？”
- “这个 protein 的 developability / CMC 怎么样？”

## 实际对真实数据库数据做了什么

## 字段标准化

本次已经完成的标准化：

- 空值统一：`None`、空字符串、`nan`、`null`、`n/a` 会被统一处理为空。
- 布尔值统一：字符串 `true/false` 归一成布尔值，渲染时统一输出为 `Yes/No`。
- `NaN` 清洗：JSONL 元数据中的 `NaN` 会在入库前递归转成 `None`，避免 PostgreSQL `JSONB` 报错。

本次没有完整完成的部分：

- 单位没有做跨表单位换算或统一量纲映射。
- 枚举值没有做全局 ontology / controlled vocabulary 收敛，只做了基础显示归一。

因此更准确的说法是：

- `空值 / 布尔 / 脏值` 标准化已经完成。
- `单位 / 枚举值` 目前是“保留并模板化显示”，不是“全局语义统一”。

对应实现位于：

- [schema_tables_processor.py](<local_repo_path>/src/ragkb/ingest/schema_tables_processor.py)
- [loaders.py](<local_repo_path>/src/ragkb/ingest/loaders.py)

## 主外键检查

本次对 `schema_tables/` 做了主外键审计，并输出到：

- [fk_report.json](<local_repo_path>/data/schema_tables_rag_ready/fk_report.json)

实际识别出 15 条表间关系，并且这些已识别关系的 `orphan_rows` 都是 `0`。几个关键例子如下：

| 关系 | 非空行数 | 匹配行数 | orphan_rows |
|---|---:|---:|---:|
| `domains.protein_id -> proteins.protein_id` | 1996 | 1996 | 0 |
| `interactions.domain_id -> domains.domain_id` | 1996 | 1996 | 0 |
| `affinity_data.interaction_id -> interactions.interaction_id` | 1996 | 1996 | 0 |
| `protein_identifiers.protein_id -> proteins.protein_id` | 1270 | 1270 | 0 |
| `target_species_variants.target_concept_id -> targets_conceptual.target_concept_id` | 91 | 91 | 0 |

这说明像 `protein_id / interaction_id / affinity_id` 这类查询主链路在这批真实数据里是能稳定串起来的。

## 表级模板化

本次没有把每一行 CSV 作为“裸文本”直接塞进库，而是先渲染成适合检索的文本块。

`raw_records.jsonl` 的每一条都会带：

- `Table: <table_name>`
- `Primary Key: <pk_field> = <pk_value>`
- 正文是有序字段行，例如 `Domain Id: ...`、`Interaction Id: ...`、`Value: ...`

这意味着 live 检索命中的结果已经是“结构化模板文本”，而不是无头无尾的 CSV 行片段。

## 元数据补全

所有三层 JSONL 都补了最基本的检索元数据：

- `table_name`
- `primary_key_field`
- `primary_key_value`
- `foreign_keys`
- `foreign_key_targets`
- `card_type`
- `record_type`

其中聚合卡片还额外补了：

- `protein_id`
- `interaction_id`
- `domain_ids`
- `interaction_ids`
- `table_sources`

这意味着后续不管是做检索过滤、追溯来源，还是做二次分析，都已经有足够的结构化 metadata 支撑。

## 去冗余

本次已经做的去冗余包括：

- 空值和无信息字段不写入正文。
- 原始行文本把主键更多放在 header / metadata，而不是在正文里反复重复。
- 聚合卡片按业务对象重组，减少跨表相同字段在答案侧的重复曝光。

本次没有做的进一步去冗余包括：

- 没有对所有表做“重复列语义归并”规则表。
- 没有对所有流水字段做单独白名单 / 黑名单治理。

因此这里是“已有基础去冗余”，不是“字段治理已经完全收口”。

## 检索粒度设计

本次已经实现两层检索粒度：

| 层级 | 文件 | 用途 |
|---|---|---|
| 原始分表行索引 | `raw_records.jsonl` | 精确追溯、审计、低层字段检索 |
| 蛋白聚合卡片 | `protein_cards.jsonl` | 回答 protein 视角问题 |
| interaction 聚合卡片 | `interaction_cards.jsonl` | 回答 interaction / affinity 视角问题 |

这里最关键的一点是：

- 本次重点是“结构化重组 + 查询路径聚合”
- 不是“先做传统中文分词”

实际上，BGE-M3 在 embedding 时会自己做 tokenizer / subword 级编码；我们没有额外引入中文分词字典把 CSV 切词后再入库。

## 真实处理产物

处理产物都在：

- [schema_tables_rag_ready](<local_repo_path>/data/schema_tables_rag_ready)

核心文件如下：

| 文件 | 作用 |
|---|---|
| [summary.json](<local_repo_path>/data/schema_tables_rag_ready/summary.json) | 本次处理汇总 |
| [raw_records.jsonl](<local_repo_path>/data/schema_tables_rag_ready/raw_records.jsonl) | 原始分表行索引 |
| [protein_cards.jsonl](<local_repo_path>/data/schema_tables_rag_ready/protein_cards.jsonl) | 蛋白聚合卡片 |
| [interaction_cards.jsonl](<local_repo_path>/data/schema_tables_rag_ready/interaction_cards.jsonl) | interaction 聚合卡片 |
| [fk_report.json](<local_repo_path>/data/schema_tables_rag_ready/fk_report.json) | 主外键审计结果 |

真实处理规模：

| 指标 | 数值 |
|---|---:|
| `table_count` | 31 |
| `raw_record_count` | 86564 |
| `protein_card_count` | 1996 |
| `interaction_card_count` | 1996 |
| `relationship_count` | 15 |

## live 导入结果

最终 live 表：

- 表名：`rag_documents_bge_m3`
- 总行数：`90556`
- `distinct source`：`33`

这说明三层数据都已进入 live RAG。

live 表最终 `per-source` 统计如下：

| source | rows |
|---|---:|
| `affinity_data.csv` | 1996 |
| `bcell_epitope_results.csv` | 1996 |
| `cmc_data.csv` | 1996 |
| `developability_results.csv` | 1996 |
| `digestive_assays.csv` | 24 |
| `domains.csv` | 1996 |
| `ecoli_expression_results.csv` | 1996 |
| `foldseek_results.csv` | 1996 |
| `functional_annotations.csv` | 922 |
| `immunogenicity_summary.csv` | 1996 |
| `interaction_cards.jsonl` | 1996 |
| `interactions.csv` | 1996 |
| `loop_annotations.csv` | 3383 |
| `loop_flexibility_results.csv` | 3383 |
| `manual_review_audit.csv` | 1996 |
| `mhci_results.csv` | 1996 |
| `mhcii_results.csv` | 1996 |
| `oral_results.csv` | 1996 |
| `pipeline_versions.csv` | 5 |
| `plmsearch_results.csv` | 38079 |
| `protein_cards.jsonl` | 1996 |
| `protein_flexibility_summary.csv` | 1996 |
| `protein_identifiers.csv` | 1270 |
| `proteins.csv` | 1996 |
| `protrek_results.csv` | 1996 |
| `result_metadata.csv` | 13 |
| `sources.csv` | 1052 |
| `structural_info.csv` | 1996 |
| `structure_refinement_history.csv` | 97 |
| `target_species_variants.csv` | 216 |
| `targets_conceptual.csv` | 196 |
| `ted_results.csv` | 1996 |
| `trusted_source_qc.csv` | 1996 |

## 剩余恢复与断点问题

本次还额外补了一套“只灌剩余部分”的恢复链路，解决了“中断后从头重放太慢”的问题：

| 文件 | 作用 |
|---|---|
| [resume_remaining_live_rag_ingest.ps1](<local_path_removed>/scripts/resume_remaining_live_rag_ingest.ps1) | Windows 侧一键恢复入口 |
| [resume_remaining_live_rag_ingest.py](<local_repo_path>/scripts/resume_remaining_live_rag_ingest.py) | WSL 侧实际恢复逻辑 |
| [build_remaining_jsonl_from_db.py](<local_repo_path>/scripts/build_remaining_jsonl_from_db.py) | 从数据库中扣除已导入 `(source, chunk_id)`，生成剩余 JSONL |

这条恢复链最后也已经验证跑通，并且实际用于把最后的剩余数据补齐。

## Smoke Test 结果

## CLI smoke test

CLI `ask` 路径已验证通过。测试查询为：

- `ITI-D2 INT-00001`

返回结果命中了正确的蛋白卡片内容，包含：

- `Protein Card: ITI-D2`
- `Protein ID: PROT-00007`
- `Interactions: INT-00001`
- `Affinity: 6.2 (Experimental)`

这说明基于 live 表的直连问答路径已经能命中关键业务对象。

## API smoke test

API 路径也已验证通过。测试方式是临时起服务、测完后关闭，不留后台常驻服务。

通过项：

| 路径 | 结果 |
|---|---|
| `GET /health` | `200` |
| `GET /api/v1/health` | `200` |
| `POST /api/v1/query` | `200` |

`/api/v1/query` 使用同一查询：

- `ITI-D2 INT-00001`

返回了正确的 extractive 答案，说明 API 层和查询层已经打通。

## 本次实际修复的问题

为了把 live 导入和 smoke test 跑通，本次顺手修了几处真实问题：

| 问题 | 处理 |
|---|---|
| JSONL metadata 中的 `NaN` 导致 PostgreSQL `JSONB` 入库失败 | 在 loader 中递归清洗 `NaN/Inf -> None` |
| `service.py` 存在 `IndentationError` | 修复 `probe_database()` 缩进 |
| API 启动被 `langgraph` 顶层依赖卡住 | 改为只在 `engine='langgraph'` 时按需导入 |
| WSL venv 缺 API 运行依赖 | 安装 `fastapi`、`uvicorn`、`python-multipart`、`starlette` |

对应回归测试：

| 测试文件 | 作用 |
|---|---|
| [test_jsonl_loader.py](<local_repo_path>/tests/test_jsonl_loader.py) | 防止 `NaN` metadata 回归 |
| [test_service_import.py](<local_repo_path>/tests/test_service_import.py) | 防止 `service.py` 语法错误和 `langgraph` eager import 回归 |

## 已完成与待继续

本次已完成：

- 真实 `schema_tables/` 数据的标准化、模板化、关系审计、聚合卡片生成
- 三层索引进入 live RAG
- CLI live smoke test
- API live smoke test
- 剩余恢复链路

本次部分完成但仍建议继续：

- 单位统一目前还是“字段保留 + 模板化输出”，不是“全局单位换算”
- 枚举值还没有做统一枚举表 / ontology 映射
- 字段冗余治理还有继续压缩空间
- API 运行依赖目前是“现场补齐”，后续建议把 WSL venv 构建流程固化

下一步最值得做的事情：

1. 把单位和枚举值治理做成显式规则表
2. 给 `protein_cards` / `interaction_cards` 增加更细的 metadata 过滤字段
3. 在 API / CLI 上补回归脚本，把 smoke test 固化成一条命令

## 一句话结论

这次真正完成的不是“对表数据做分词”，而是：

- 结构化重组
- 字段模板化
- 跨表聚合
- live RAG 导入
- live 查询链路验证

也就是说，`schema_tables/` 现在已经从“原始分表 CSV”变成了“可检索、可追溯、可问答”的 live RAG 数据层。
