from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragkb.ingest.schema_tables_processor import build_and_export_schema_tables


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RAG-ready raw rows and aggregate cards from schema_tables CSVs.")
    parser.add_argument(
        "--schema-dir",
        default=r"<local_path_removed>\总表\normalized\schema_tables",
        help="Directory containing normalized schema table CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        default=r"<local_path_removed>\总表\normalized\rag_ready",
        help="Directory where processed raw records, cards, and reports will be written.",
    )
    args = parser.parse_args()

    summary = build_and_export_schema_tables(Path(args.schema_dir), Path(args.output_dir))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
