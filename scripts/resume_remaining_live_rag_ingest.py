from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from ragkb.config import Settings
from ragkb.ingest.pipeline import run_ingest


REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPO_ROOT / "data" / "schema_tables_rag_ready"
RESUME_DIR = SOURCE_DIR / "resume_remaining"
LOG_PATH = SOURCE_DIR / "logs" / "live_ingest.log"
MANIFEST_PATH = RESUME_DIR / "manifest.json"

TARGET_FILES = [
    RESUME_DIR / "raw_records.remaining.jsonl",
    RESUME_DIR / "protein_cards.remaining.jsonl",
    RESUME_DIR / "interaction_cards.remaining.jsonl",
]


def log_line(message: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(message + "\n")


def prepare_remaining_files(table: str) -> dict:
    from build_remaining_jsonl_from_db import main as build_main
    import sys

    argv_backup = sys.argv[:]
    sys.argv = [
        "build_remaining_jsonl_from_db.py",
        "--table",
        table,
        "--input-dir",
        str(SOURCE_DIR),
        "--output-dir",
        str(RESUME_DIR),
        "--manifest",
        str(MANIFEST_PATH),
        "--pg-host",
        os.getenv("PGHOST", "localhost"),
        "--pg-port",
        str(os.getenv("PGPORT", "5432")),
        "--pg-db",
        os.getenv("PGDATABASE", "ragkb"),
        "--pg-user",
        os.getenv("PGUSER", "ragkb"),
        "--pg-password",
        os.getenv("PGPASSWORD", "ragkb"),
    ]
    try:
        build_main()
    finally:
        sys.argv = argv_backup

    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume live ingest using only rows missing from the target table.")
    parser.add_argument("--table", default="rag_documents_bge_m3")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bge-batch-size", type=int, default=16)
    parser.add_argument("--bge-max-length", type=int, default=4096)
    args = parser.parse_args()

    load_dotenv(REPO_ROOT / ".env")

    os.environ["PGTABLE"] = args.table
    os.environ["BGE_M3_BATCH_SIZE"] = str(args.bge_batch_size)
    os.environ["BGE_M3_MAX_LENGTH"] = str(args.bge_max_length)
    os.environ["EMBEDDING_MODEL"] = "<local_path_removed>"

    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    manifest = prepare_remaining_files(args.table)

    if args.prepare_only:
        return

    log_line(f"[resume] resuming remaining-only live ingest into {args.table}")
    settings = Settings()

    for remaining_file in TARGET_FILES:
        if not remaining_file.exists() or remaining_file.stat().st_size == 0:
            log_line(f"[resume] skip empty {remaining_file.as_posix()}")
            continue

        log_line(f"[resume] ingest remaining {remaining_file.as_posix()}")
        inserted = run_ingest(
            input_path=str(remaining_file),
            settings=settings,
            batch_size=args.batch_size,
        )
        log_line(f"[resume] finished remaining {remaining_file.as_posix()} inserted={inserted}")

    log_line("[resume] remaining-only live ingest complete")


if __name__ == "__main__":
    main()
