# LLM RAG Knowledge Base

[English](./README.md) | **中文**

这是面向 FBBP 领域数据的生产形态 RAG 知识库，重点不是单次问答，而是可靠检索、可追踪引用、数据治理、API 服务和可重复评估。

## 核心能力

- LangGraph 查询路由与证据组合
- pgvector 向量检索与关键词混合检索
- 结构、标识符和文档内容的轻量重排
- OpenAI-compatible 与本地 vLLM 生成接口
- CLI、FastAPI 和离线评估入口
- 数据摄取、质量门控和检索后端消融

## 快速导航

| 目标 | 入口 |
|---|---|
| 五分钟样例 | [docs/FIVE_MINUTE_DEMO.md](./docs/FIVE_MINUTE_DEMO.md) |
| 数据治理 | [docs/DATA_GOVERNANCE.md](./docs/DATA_GOVERNANCE.md) |
| 默认配置 | [configs/default.yaml](./configs/default.yaml) |
| Python 包 | [src/ragkb/](./src/ragkb/) |
| 测试 | [	ests/](./tests/) |
| 最终结果 | [FINAL_RESULT_SUMMARY.md](./FINAL_RESULT_SUMMARY.md) |

## 评估分层

- 25 行 smoke regression：快速后端回归
- 120 行 formal eval：正式内部验证
- 300 行 extended eval：更宽的离线工程覆盖

## 运行边界

默认高质量路径依赖 PostgreSQL/pgvector、嵌入模型和生成端点。仓库同时提供较轻的本地 hash embedding 与 extractive 模式，便于在新环境先验证端到端流程。

详细界面说明见 [INTERFACE_GUIDE_CN.md](./INTERFACE_GUIDE_CN.md)。
