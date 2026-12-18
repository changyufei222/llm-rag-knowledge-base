from __future__ import annotations

from pathlib import Path
from typing import Iterable, Dict, List, Optional

from ragkb.config import Settings
from ragkb.embeddings import embed_texts
from ragkb.ingest.loaders import (
    load_records_from_csv,
    load_records_from_docx,
    load_records_from_jsonl,
    load_records_from_pdf,
    load_records_from_text,
)
from ragkb.storage.pgvector_store import upsert_records
from ragkb.utils.logging import get_logger


logger = get_logger(__name__)


def _iter_records(
    path: Path,
    settings: Settings,
    chunk_size: int,
    chunk_overlap: int,
    *,
    chunk_strategy: str,
    parent_chunk_size: int,
    parent_chunk_overlap: int,
) -> Iterable[Dict]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        yield from load_records_from_csv(path)
        return
    if suffix == ".jsonl":
        yield from load_records_from_jsonl(path)
        return
    if suffix == ".docx":
        yield from load_records_from_docx(
            path, chunk_size, chunk_overlap, chunk_strategy=chunk_strategy,
            parent_chunk_size=parent_chunk_size, parent_chunk_overlap=parent_chunk_overlap,
            embed_sentences=lambda texts: embed_texts(texts, settings),
        )
        return
    if suffix == ".pdf":
        yield from load_records_from_pdf(
            path, chunk_size, chunk_overlap, chunk_strategy=chunk_strategy,
            parent_chunk_size=parent_chunk_size, parent_chunk_overlap=parent_chunk_overlap,
            embed_sentences=lambda texts: embed_texts(texts, settings),
        )
        return
    if suffix in {".txt", ".md"}:
        yield from load_records_from_text(
            path, chunk_size, chunk_overlap, chunk_strategy=chunk_strategy,
            parent_chunk_size=parent_chunk_size, parent_chunk_overlap=parent_chunk_overlap,
            embed_sentences=lambda texts: embed_texts(texts, settings),
        )
        return


def run_ingest(
    input_path: str,
    settings: Settings,
    limit: Optional[int] = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    batch_size: int = 64,
    chunk_strategy: str | None = None,
    parent_chunk_size: int | None = None,
    parent_chunk_overlap: int | None = None,
) -> int:
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(str(path))

    files: List[Path] = []
    if path.is_dir():
        for p in path.rglob("*"):
            if p.suffix.lower() in {".csv", ".jsonl", ".docx", ".pdf", ".txt", ".md"}:
                files.append(p)
    else:
        files = [path]

    total = 0
    batch: List[Dict] = []

    selected_chunk_strategy = chunk_strategy or settings.chunking_strategy
    selected_parent_chunk_size = parent_chunk_size or settings.parent_chunk_size
    selected_parent_chunk_overlap = parent_chunk_overlap or settings.parent_chunk_overlap
    for f in files:
        for record in _iter_records(
            f, settings, chunk_size, chunk_overlap, chunk_strategy=selected_chunk_strategy,
            parent_chunk_size=selected_parent_chunk_size, parent_chunk_overlap=selected_parent_chunk_overlap,
        ):
            if limit is not None and total + len(batch) >= limit:
                logger.info("Reached limit=%s", limit)
                if batch:
                    total += _flush_batch(batch, settings)
                return total
            batch.append(record)
            if len(batch) >= batch_size:
                total += _flush_batch(batch, settings)
                batch = []

    if batch:
        total += _flush_batch(batch, settings)
    return total


def _flush_batch(batch: List[Dict], settings: Settings) -> int:
    texts = [r["content"] for r in batch]
    vectors = embed_texts(texts, settings)
    for r, v in zip(batch, vectors):
        r["embedding"] = v
    inserted = upsert_records(batch, settings)
    logger.info("Inserted %s records", inserted)
    return inserted
