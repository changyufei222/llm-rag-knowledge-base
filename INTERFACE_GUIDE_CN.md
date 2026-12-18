# LLM RAG 知识库底座 界面说明

[English](./INTERFACE_GUIDE_EN.md) | [中文](./INTERFACE_GUIDE_CN.md)

## 这个仓库是做什么的

知识库、数据导入、检索与质量门控层。

## 谁应该先看这个说明

关注 RAG 工程、证据来源、检索设计和离线评测的评审者。

## 仓库阅读顺序

- 先读 README.md 和 FINAL_RESULT_SUMMARY.md。
- src/ragkb/ 包含服务、检索、导入、推理和评测代码。
- data/sample/ 与 data/hf_*_sample/ 是公开 demo 数据。
- reports/ 保存正式报告快照，不包含原始私有数据。

## 上传边界

这个仓库是已经整理过的公开上传版本。上传前已经排除了本机路径、运行缓存、日志、原始私有数据、模型权重和非发布工作文件。

## 中英文切换

本文件顶部提供 English / 中文链接，可在英文界面说明和中文界面说明之间切换。
