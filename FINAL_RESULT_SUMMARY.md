# Final Result Summary

Frozen on `2026-04-16`.

This file is the official portfolio summary for `llm-rag-knowledge-base`. Use it instead of mixing `README`, `reports`, and intermediate evaluation snapshots.

## Positioning

`llm-rag-knowledge-base` is the production-oriented FBBP RAG backend that combines structured records, document retrieval, reranking, grounded answering, and quality gates.

It now exposes two clearly separated evaluation layers:

- `smoke regression`: a fast 25-row backend release gate
- `formal eval pack`: a larger checked-in pack built from public sample sources for broader portfolio validation

## Official Status

- Status: functionally complete enough for portfolio use
- Frozen summary report: `reports/完整RAG与Benchmark正式报告_2026-04-06.md`
- Scope frozen here: post-fix quality result plus benchmark-facing system summary

## Resume Evidence Chain

- One-line positioning: mixed-retrieval protein RAG backend with grounded answers and quality gates
- Reproduction command: `powershell -ExecutionPolicy Bypass -File .\scripts\run_default_eval.ps1`
- Formal eval command: `powershell -ExecutionPolicy Bypass -File .\scripts\run_formal_eval.ps1`
- Official report: `reports/完整RAG与Benchmark正式报告_2026-04-06.md`
- Key number: `answer_keyword_hit_rate_avg = 1.0` on both the fixed-20 post-fix result and the random-50 live rerun frozen in the report
- Resume bullet: built a production-style RAG system for FBBP knowledge with hybrid retrieval, reranking, prompt compression, grounded answer synthesis, and quality gates; raised the frozen post-fix answer keyword hit rate to `1.0`

## Canonical Artifacts

- `reports/完整RAG与Benchmark正式报告_2026-04-06.md`
- `reports/RAG最终复验快照_2026-04-11.md`
- `scripts/run_default_eval.ps1`
- `data/eval_packs/formal_eval_pack.jsonl`
- `data/eval_packs/formal_eval_pack_manifest.json`
- `reports/formal_eval/latest/offline_eval_summary.json`

## Notes

- This project is portfolio-ready as a system backend.
- The linked report is the frozen narrative that should be cited instead of many smaller intermediate JSON files.
- The 25-row smoke regression set is a backend guardrail, not the same thing as the separate formal benchmark project under `<local_path_removed>
