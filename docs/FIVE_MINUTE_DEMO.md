# FBBP RAG Five-Minute Demo

This is the shortest reliable path for showing the repo to someone who has never seen it before.

## One Command

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_sample_demo.ps1 -StartCompose -RunEval
```

What it does:

1. Creates `.env` from `.env.example` if needed.
2. Starts Postgres + pgvector with Docker Compose.
3. Ingests the checked-in structured sample CSV.
4. Ingests the checked-in methodology DOCX sample.
5. Runs the lightweight offline eval.
6. Builds `offline_eval_slice_summary.json` and `offline_eval_slice_summary.md`.

## Lowest-Friction Variant

If you need the fastest possible first run on a machine that does not already have the local embedding model prepared, use:

```powershell
set EMBEDDING_PROVIDER=local_hash
set ANSWER_MODE=extractive
powershell -ExecutionPolicy Bypass -File scripts\bootstrap_sample_demo.ps1 -StartCompose -RunEval
```

This mode is deliberately a demo fallback, not the main portfolio-quality configuration.

## Follow-up Query

```powershell
python -m ragkb.cli ask --question "What is a knottin?"
```

## Why This Demo Exists

- It removes the "you need to know my whole backend stack first" problem.
- It keeps the first run anchored to checked-in samples rather than private full datasets.
- It matches the CI-style release gate and the final release summary.
- It keeps the demo path separate from the larger formal eval pack, so a five-minute walkthrough does not pretend to be the full benchmark story.
