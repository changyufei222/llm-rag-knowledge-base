from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from ragkb.config import Settings
from ragkb.ingest.pipeline import run_ingest
from ragkb.runtime_cache import clear_all_runtime_caches
from ragkb.runtime_warmup import warm_runtime
from ragkb.service import (
    batch_query_knowledge,
    bootstrap_runtime_status,
    index_runtime_status,
    monitoring_runtime_status,
    query_knowledge,
    readiness_report,
    server_status,
)


def main() -> None:
    load_dotenv()
    settings = Settings()

    parser = argparse.ArgumentParser(prog="ragkb", description="RAG knowledge base CLI")
    sub = parser.add_subparsers(dest="cmd")

    ingest = sub.add_parser("ingest", help="Ingest data into pgvector")
    ingest.add_argument("--input", required=True)
    ingest.add_argument("--limit", type=int, default=None)
    ingest.add_argument("--chunk-size", type=int, default=800)
    ingest.add_argument("--chunk-overlap", type=int, default=120)
    ingest.add_argument("--batch-size", type=int, default=64)

    ask = sub.add_parser("ask", help="Ask a question")
    ask.add_argument("--question", required=True)
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--mode", choices=["extractive", "openai"], default=None)
    ask.add_argument("--engine", choices=["direct", "langgraph"], default="langgraph")
    ask.add_argument("--filter", action="append", default=[], help="Field filter: field=val, field~substr, field>=1")
    ask.add_argument("--record-type", choices=["csv", "doc", "docx", "pdf", "text"], default=None)
    ask.add_argument("--include-reasoning-steps", action="store_true")
    ask.add_argument("--enable-prompt-compression", action="store_true")
    ask.add_argument("--enable-online-quality-monitoring", action="store_true")

    batch_ask = sub.add_parser("batch-ask", help="Run a batch of questions from JSON/JSONL")
    batch_ask.add_argument("--input", required=True, help="Path to a JSON array or JSONL file of query payloads")
    batch_ask.add_argument("--output", default=None, help="Optional path to write the batch response JSON")
    batch_ask.add_argument("--max-concurrency", type=int, default=None)

    feedback = sub.add_parser("feedback", help="Store feedback")
    feedback.add_argument("--question", required=True)
    feedback.add_argument("--answer", required=True)
    feedback.add_argument("--score", type=int, required=True)
    feedback.add_argument("--output", default="data/feedback.jsonl")

    ev = sub.add_parser("eval", help="Run offline evaluation")
    ev.add_argument("--config", default="configs/default.yaml")

    reset = sub.add_parser("reset", help="Drop and recreate vector table")

    schema_apply = sub.add_parser("schema-apply", help="Apply schema/indexes to existing pgvector table(s)")
    schema_apply.add_argument("--table", action="append", default=[], help="Table name to migrate; repeat for multiple tables")

    warmup = sub.add_parser("warmup", help="Run runtime warm-up probes")
    warmup.add_argument("--force", action="store_true")
    warmup.add_argument("--include-reranker", action="store_true")
    warmup.add_argument("--include-llm", action="store_true")

    health = sub.add_parser("health-check", help="Report health and readiness status")
    health.add_argument("--with-warmup", action="store_true")

    bootstrap = sub.add_parser("bootstrap-check", help="Report provider/module bootstrap readiness")

    index_check = sub.add_parser("index-check", help="Report pgvector ANN index status and optional EXPLAIN plan")
    index_check.add_argument("--table", action="append", default=[], help="Table name to inspect; repeat for multiple tables")
    index_check.add_argument("--include-plan", action="store_true")

    monitor = sub.add_parser("monitor-report", help="Summarize monitoring events and alerts")

    args = parser.parse_args()

    if args.cmd == "ingest":
        total = run_ingest(
            input_path=args.input,
            settings=settings,
            limit=args.limit,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            batch_size=args.batch_size,
        )
        print(f"Inserted {total} records")
    elif args.cmd == "ask":
        result = query_knowledge(
            settings=settings,
            query=args.question,
            top_k=args.top_k,
            record_type=args.record_type,
            filters=args.filter,
            include_answer=True,
            include_evidence=False,
            include_reasoning_steps=args.include_reasoning_steps,
            enable_prompt_compression=args.enable_prompt_compression,
            enable_online_quality_monitoring=args.enable_online_quality_monitoring,
            answer_mode=args.mode,
            engine=args.engine,
        )
        if args.include_reasoning_steps or args.enable_prompt_compression or args.enable_online_quality_monitoring:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(result.get("answer", ""))
    elif args.cmd == "batch-ask":
        input_path = Path(args.input)
        if not input_path.exists():
            raise FileNotFoundError(f"Batch input does not exist: {input_path}")
        if input_path.suffix.lower() == ".json":
            payloads = json.loads(input_path.read_text(encoding="utf-8"))
        else:
            payloads = [
                json.loads(line)
                for line in input_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if not isinstance(payloads, list):
            raise RuntimeError("Batch input must be a JSON array or JSONL list of payloads.")
        summary = batch_query_knowledge(
            settings=settings,
            requests=payloads,
            max_concurrency=args.max_concurrency,
        )
        rendered = json.dumps(summary, ensure_ascii=False, indent=2)
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered, encoding="utf-8")
            print(f"Batch response saved to {output_path}")
        else:
            print(rendered)
    elif args.cmd == "feedback":
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "question": args.question,
            "answer": args.answer,
            "score": args.score,
        }
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"Feedback saved to {out_path}")
    elif args.cmd == "eval":
        from ragkb.eval.offline_eval import run_eval

        summary = run_eval(args.config)
        print("Offline eval completed")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.cmd == "reset":
        from ragkb.storage.pgvector_store import reset_table

        reset_table(settings)
        clear_all_runtime_caches()
        print(f"Reset table: {settings.pg_table}")
    elif args.cmd == "schema-apply":
        from ragkb.storage.pgvector_store import ensure_schema_for_tables

        tables = args.table or [settings.pg_table]
        applied = ensure_schema_for_tables(settings, tables)
        print(f"Applied schema to {len(applied)} table(s): {', '.join(applied)}")
    elif args.cmd == "warmup":
        summary = warm_runtime(
            settings,
            force=args.force,
            include_reranker=args.include_reranker or None,
            include_llm=args.include_llm or None,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.cmd == "health-check":
        warmup_summary = None
        if args.with_warmup:
            warmup_summary = warm_runtime(settings, force=True, include_reranker=True, include_llm=True)
        summary = server_status(settings, runtime_warmup=warmup_summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.cmd == "bootstrap-check":
        print(json.dumps(bootstrap_runtime_status(settings), ensure_ascii=False, indent=2))
    elif args.cmd == "index-check":
        tables = args.table or [settings.pg_table]
        print(json.dumps(index_runtime_status(settings, tables=tables, include_plan=args.include_plan), ensure_ascii=False, indent=2))
    elif args.cmd == "monitor-report":
        print(json.dumps(monitoring_runtime_status(), ensure_ascii=False, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
