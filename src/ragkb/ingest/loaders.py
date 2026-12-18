from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List

from docx import Document

from ragkb.ingest.chunking import SentenceEmbedder, chunk_document, fixed_char_chunks


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    return [item["content"] for item in fixed_char_chunks(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)]


def _document_records(
    path: Path,
    *,
    text: str,
    record_type: str,
    chunk_size: int,
    chunk_overlap: int,
    chunk_strategy: str = "fixed_char",
    parent_chunk_size: int = 2400,
    parent_chunk_overlap: int = 240,
    embed_sentences: SentenceEmbedder | None = None,
) -> Iterable[Dict]:
    chunks = chunk_document(
        text,
        strategy=chunk_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        parent_chunk_size=parent_chunk_size,
        parent_chunk_overlap=parent_chunk_overlap,
        embed_sentences=embed_sentences,
    )
    for index, chunk in enumerate(chunks):
        metadata = {
            "source_path": str(path),
            "record_type": record_type,
            "chunk_strategy": chunk["strategy"],
            **{key: value for key, value in chunk.items() if key != "content"},
        }
        yield {
            "source": str(path.name),
            "chunk_id": f"{record_type}_{index}",
            "content": chunk["content"],
            "metadata": metadata,
        }


def _get(row: Dict[str, str], key: str) -> str | None:
    if key in row:
        return row.get(key)
    if key == "File_Name" and "\ufeffFile_Name" in row:
        return row.get("\ufeffFile_Name")
    return None


def _render_row(row: Dict[str, str], fields: List[str]) -> str:
    parts: List[str] = []
    for f in fields:
        v = _get(row, f)
        if v:
            parts.append(f"{f}: {v}")
    if not parts:
        parts = [f"{k}: {v}" for k, v in row.items() if v]
    return "\n".join(parts)


def _sanitize_json_value(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json_value(item) for item in value]
    return value


def load_records_from_csv(path: Path) -> Iterable[Dict]:
    key_fields = [
        "File_Name",
        "Scaffold_Category",
        "Final_Tested_Sequence",
        "Proteins_canonical_name",
        "Proteins_description",
        "Targets_gene_name",
        "Targets_species_name",
        "Affinity_Data_value",
        "Affinity_Data_unit",
        "Structural_Info_method",
        "PDB_Resolution_A",
        "Sources_title",
        "Sources_identifier",
        "Sources_publication_date",
    ]
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            if "\ufeffFile_Name" in row and "File_Name" not in row:
                row["File_Name"] = row.get("\ufeffFile_Name")
            content = _render_row(row, key_fields)
            yield {
                "source": str(path.name),
                "chunk_id": f"row_{idx}",
                "content": content,
                "metadata": {**row, "record_type": "csv", "table_name": path.stem},
            }


def load_records_from_jsonl(path: Path) -> Iterable[Dict]:
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            metadata = _sanitize_json_value(dict(row.get("metadata", {}) or {}))
            metadata.setdefault("record_type", "jsonl")
            if "table_name" not in metadata and path.stem:
                metadata["table_name"] = path.stem
            yield {
                "source": row.get("source") or str(path.name),
                "chunk_id": row.get("chunk_id") or f"jsonl_{idx}",
                "content": row.get("content", ""),
                "metadata": metadata,
            }


def load_records_from_docx(
    path: Path,
    chunk_size: int,
    chunk_overlap: int,
    *,
    chunk_strategy: str = "fixed_char",
    parent_chunk_size: int = 2400,
    parent_chunk_overlap: int = 240,
    embed_sentences: SentenceEmbedder | None = None,
) -> Iterable[Dict]:
    doc = Document(str(path))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    full_text = "\n".join(paragraphs)
    yield from _document_records(
        path, text=full_text, record_type="docx", chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        chunk_strategy=chunk_strategy, parent_chunk_size=parent_chunk_size,
        parent_chunk_overlap=parent_chunk_overlap, embed_sentences=embed_sentences,
    )


def load_records_from_pdf(
    path: Path,
    chunk_size: int,
    chunk_overlap: int,
    *,
    chunk_strategy: str = "fixed_char",
    parent_chunk_size: int = 2400,
    parent_chunk_overlap: int = 240,
    embed_sentences: SentenceEmbedder | None = None,
) -> Iterable[Dict]:
    try:
        from pypdf import PdfReader
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("Install pypdf to ingest PDF files: pip install pypdf") from exc

    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(text)
    full_text = "\n".join(pages)
    yield from _document_records(
        path, text=full_text, record_type="pdf", chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        chunk_strategy=chunk_strategy, parent_chunk_size=parent_chunk_size,
        parent_chunk_overlap=parent_chunk_overlap, embed_sentences=embed_sentences,
    )


def load_records_from_text(
    path: Path,
    chunk_size: int,
    chunk_overlap: int,
    *,
    chunk_strategy: str = "fixed_char",
    parent_chunk_size: int = 2400,
    parent_chunk_overlap: int = 240,
    embed_sentences: SentenceEmbedder | None = None,
) -> Iterable[Dict]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    yield from _document_records(
        path, text=text, record_type="text", chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        chunk_strategy=chunk_strategy, parent_chunk_size=parent_chunk_size,
        parent_chunk_overlap=parent_chunk_overlap, embed_sentences=embed_sentences,
    )
