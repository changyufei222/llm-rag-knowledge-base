from __future__ import annotations

import re
from typing import Any, Callable


Chunk = dict[str, Any]
SentenceEmbedder = Callable[[list[str]], list[list[float]]]

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{2,}|[\u4e00-\u9fff]{2,}")

CHUNKING_STRATEGIES = {
    "fixed_char": {"description": "bounded character windows", "requires_embeddings": False},
    "sentence_window": {"description": "sentence windows with neighboring context", "requires_embeddings": False},
    "parent_child": {"description": "child retrieval with parent context expansion", "requires_embeddings": False},
    "semantic_breakpoint": {"description": "embedding similarity topic boundaries", "requires_embeddings": True},
}


def chunking_strategy_spec(name: str) -> dict[str, Any]:
    normalized = str(name or "fixed_char").strip().lower()
    if normalized not in CHUNKING_STRATEGIES:
        raise ValueError(f"Unsupported chunking strategy: {name}")
    return dict(CHUNKING_STRATEGIES[normalized])


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_BOUNDARY.split(text) if part.strip()]


def fixed_char_chunks(text: str, *, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    if chunk_size <= 0:
        return [{"content": text, "start": 0, "end": len(text), "strategy": "fixed_char"}] if text.strip() else []
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        content = text[start:end].strip()
        if content:
            chunks.append({"content": content, "start": start, "end": end, "strategy": "fixed_char"})
        if end == len(text):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def sentence_window_chunks(text: str, *, chunk_size: int, window_sentences: int = 1) -> list[Chunk]:
    sentences = split_sentences(text)
    if not sentences:
        return []
    chunks: list[Chunk] = []
    index = 0
    while index < len(sentences):
        selected: list[str] = []
        total = 0
        while index + len(selected) < len(sentences):
            candidate = sentences[index + len(selected)]
            if selected and total + len(candidate) + 1 > chunk_size:
                break
            selected.append(candidate)
            total += len(candidate) + 1
        if not selected:
            selected = [sentences[index][:chunk_size]]
        left = max(0, index - window_sentences)
        right = min(len(sentences), index + len(selected) + window_sentences)
        chunks.append(
            {
                "content": "\n".join(sentences[left:right]),
                "start_sentence": left,
                "end_sentence": right,
                "strategy": "sentence_window",
            }
        )
        index += len(selected)
    return chunks


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def semantic_breakpoint_chunks(
    text: str,
    *,
    chunk_size: int,
    embed_sentences: SentenceEmbedder,
    breakpoint_similarity: float = 0.55,
) -> list[Chunk]:
    """Use adjacent sentence embedding similarity to form topic-preserving chunks."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    vectors = embed_sentences(sentences)
    if len(vectors) != len(sentences):
        raise ValueError("Sentence embedder returned a different number of vectors")
    groups: list[list[str]] = [[]]
    current_length = 0
    for index, sentence in enumerate(sentences):
        starts_new_topic = index > 0 and _cosine(vectors[index - 1], vectors[index]) < breakpoint_similarity
        exceeds_limit = bool(groups[-1]) and current_length + len(sentence) + 1 > chunk_size
        if starts_new_topic or exceeds_limit:
            groups.append([])
            current_length = 0
        groups[-1].append(sentence)
        current_length += len(sentence) + 1
    return [
        {"content": "\n".join(group), "strategy": "semantic_breakpoint", "sentence_count": len(group)}
        for group in groups
        if group
    ]


def parent_child_chunks(
    text: str,
    *,
    child_chunk_size: int,
    child_chunk_overlap: int,
    parent_chunk_size: int,
    parent_chunk_overlap: int,
) -> list[Chunk]:
    records: list[Chunk] = []
    for parent_index, parent in enumerate(
        fixed_char_chunks(text, chunk_size=parent_chunk_size, chunk_overlap=parent_chunk_overlap)
    ):
        parent_id = f"parent_{parent_index}"
        for child_index, child in enumerate(
            fixed_char_chunks(parent["content"], chunk_size=child_chunk_size, chunk_overlap=child_chunk_overlap)
        ):
            records.append(
                {
                    **child,
                    "strategy": "parent_child",
                    "parent_chunk_id": parent_id,
                    "parent_content": parent["content"],
                    "child_index": child_index,
                }
            )
    return records


def chunk_document(
    text: str,
    *,
    strategy: str,
    chunk_size: int,
    chunk_overlap: int,
    parent_chunk_size: int,
    parent_chunk_overlap: int,
    embed_sentences: SentenceEmbedder | None = None,
) -> list[Chunk]:
    normalized = str(strategy or "fixed_char").strip().lower()
    chunking_strategy_spec(normalized)
    if normalized == "fixed_char":
        return fixed_char_chunks(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if normalized == "sentence_window":
        return sentence_window_chunks(text, chunk_size=chunk_size)
    if normalized == "parent_child":
        return parent_child_chunks(
            text,
            child_chunk_size=chunk_size,
            child_chunk_overlap=chunk_overlap,
            parent_chunk_size=parent_chunk_size,
            parent_chunk_overlap=parent_chunk_overlap,
        )
    if normalized == "semantic_breakpoint":
        if embed_sentences is None:
            raise ValueError("semantic_breakpoint requires an embed_sentences callable")
        return semantic_breakpoint_chunks(text, chunk_size=chunk_size, embed_sentences=embed_sentences)
    raise ValueError(f"Unsupported chunking strategy: {strategy}")
