from __future__ import annotations

import argparse
import json
from pathlib import Path

import psycopg


TARGET_FILES = [
    "raw_records.jsonl",
    "protein_cards.jsonl",
    "interaction_cards.jsonl",
]


def load_existing_pairs(
    host: str,
    port: int,
    dbname: str,
    user: str,
    password: str,
    table: str,
) -> set[tuple[str, str]]:
    query = f"SELECT source, chunk_id FROM {table};"
    with psycopg.connect(
        host=host,
        port=port,
        dbname=dbname,
        user=user,
        password=password,
        connect_timeout=5,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            return {(row[0], row[1]) for row in cur.fetchall()}


def filter_file(input_path: Path, output_path: Path, existing: set[tuple[str, str]]) -> dict[str, int]:
    total = 0
    kept = 0
    skipped = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open("r", encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            total += 1
            row = json.loads(line)
            key = (row.get("source", ""), row.get("chunk_id", ""))
            if key in existing:
                skipped += 1
                continue
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1

    return {"total": total, "kept": kept, "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description="Build JSONL files containing only rows missing from the live RAG table.")
    parser.add_argument("--table", default="rag_documents_bge_m3")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--pg-host", default="localhost")
    parser.add_argument("--pg-port", type=int, default=5432)
    parser.add_argument("--pg-db", default="ragkb")
    parser.add_argument("--pg-user", default="ragkb")
    parser.add_argument("--pg-password", default="ragkb")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    manifest_path = Path(args.manifest)

    existing = load_existing_pairs(
        host=args.pg_host,
        port=args.pg_port,
        dbname=args.pg_db,
        user=args.pg_user,
        password=args.pg_password,
        table=args.table,
    )

    summary: dict[str, object] = {
        "table": args.table,
        "existing_pair_count": len(existing),
        "files": {},
    }

    for name in TARGET_FILES:
        input_path = input_dir / name
        output_path = output_dir / name.replace(".jsonl", ".remaining.jsonl")
        stats = filter_file(input_path, output_path, existing)
        summary["files"][name] = {
            **stats,
            "output_path": str(output_path),
        }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
