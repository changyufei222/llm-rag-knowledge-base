from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable, List, Optional

from ragkb.config import Settings


_TOKEN_RE = re.compile(r"[A-Za-z0-9_\\-\\+]+")
_BGE_M3_MODEL: Optional[object] = None
_BGE_M3_MODEL_NAME: Optional[str] = None


def _normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return vec
    return [v / norm for v in vec]


def _hash_embed(text: str, dim: int) -> List[float]:
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall(text.lower())
    for tok in tokens:
        h = hashlib.md5(tok.encode("utf-8")).hexdigest()
        idx = int(h[:8], 16) % dim
        sign = 1.0 if int(h[8:9], 16) % 2 == 0 else -1.0
        vec[idx] += sign
    return _normalize(vec)


def _bge_use_fp16(settings: Settings) -> bool:
    mode = settings.bge_m3_use_fp16.strip().lower()
    if mode in {"1", "true", "yes", "on"}:
        return True
    if mode in {"0", "false", "no", "off"}:
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _ensure_transformers_import_compat() -> None:
    try:
        from transformers.utils import import_utils
    except Exception:
        return

    if hasattr(import_utils, "is_torch_fx_available"):
        return

    def _is_torch_fx_available() -> bool:
        try:
            import torch.fx  # noqa: F401

            return True
        except Exception:
            return False

    import_utils.is_torch_fx_available = _is_torch_fx_available


def _get_bge_m3_model(settings: Settings):
    global _BGE_M3_MODEL, _BGE_M3_MODEL_NAME
    resolved_model_name = settings.resolved_embedding_model()
    if _BGE_M3_MODEL is None or _BGE_M3_MODEL_NAME != resolved_model_name:
        _ensure_transformers_import_compat()
        from FlagEmbedding.inference.embedder.encoder_only.m3 import M3Embedder as BGEM3FlagModel

        _BGE_M3_MODEL = BGEM3FlagModel(
            resolved_model_name,
            use_fp16=_bge_use_fp16(settings),
        )
        _BGE_M3_MODEL_NAME = resolved_model_name
    return _BGE_M3_MODEL


def _embed_with_bge_m3(texts: List[str], settings: Settings) -> List[List[float]]:
    model = _get_bge_m3_model(settings)
    encoded = model.encode(
        texts,
        batch_size=settings.bge_m3_batch_size,
        max_length=settings.bge_m3_max_length,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    vectors = encoded.get("dense_vecs") if isinstance(encoded, dict) else None
    if vectors is None:
        raise RuntimeError("BGEM3FlagModel.encode() did not return dense_vecs.")
    if len(vectors) > 0 and settings.embedding_dim and len(vectors[0]) != settings.embedding_dim:
        raise ValueError(
            f"BGE-M3 returned dimension {len(vectors[0])}, but EMBEDDING_DIM is {settings.embedding_dim}."
        )
    return [list(map(float, vec)) for vec in vectors]


def embed_texts(texts: Iterable[str], settings: Settings) -> List[List[float]]:
    provider = settings.embedding_provider
    materialized = list(texts)
    if provider == "local_hash":
        return [_hash_embed(t, settings.embedding_dim) for t in materialized]
    if provider == "bge_m3":
        return _embed_with_bge_m3(materialized, settings)
    if provider == "openai":
        from ragkb.openai_client import get_embedding_client

        client = get_embedding_client()
        params = {
            "model": settings.embedding_model,
            "input": materialized,
            "encoding_format": "float",
        }
        if settings.embedding_dim:
            params["dimensions"] = settings.embedding_dim
        resp = client.embeddings.create(**params)
        return [item.embedding for item in resp.data]
    raise ValueError(f"Unknown embedding provider: {provider}")
