from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[2]
_DOTENV_LOADED = False


def _ensure_repo_dotenv_loaded() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    dotenv_path = REPO_ROOT / ".env"
    if dotenv_path.exists():
        load_dotenv(dotenv_path, override=False)
    _DOTENV_LOADED = True


def _env(name: str, default: str) -> str:
    _ensure_repo_dotenv_loaded()
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_float_multi(names: tuple[str, ...], default: float) -> float:
    _ensure_repo_dotenv_loaded()
    for name in names:
        value = os.getenv(name)
        if value:
            return float(value)
    return float(default)


def _env_bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0") == "1"


def _resolve_repo_relative_path(value: str) -> str:
    normalized = value.strip().replace("\\", "/")
    if not normalized:
        return normalized
    if normalized.startswith("~"):
        return str(Path(normalized).expanduser())
    if Path(normalized).is_absolute():
        return normalized
    if normalized.startswith("."):
        return str((REPO_ROOT / normalized).resolve())
    return normalized


@dataclass
class Settings:
    pg_host: str = field(default_factory=lambda: _env("PGHOST", "localhost"))
    pg_port: int = field(default_factory=lambda: _env_int("PGPORT", 5432))
    pg_db: str = field(default_factory=lambda: _env("PGDATABASE", "ragkb"))
    pg_user: str = field(default_factory=lambda: _env("PGUSER", "ragkb"))
    pg_password: str = field(default_factory=lambda: _env("PGPASSWORD", "ragkb"))
    pg_table: str = field(default_factory=lambda: _env("PGTABLE", "rag_documents_bge_m3"))
    # ParadeDB keeps the BM25 index in a table that is separate from the
    # pgvector table so the existing vector snapshot remains unchanged.
    pg_bm25_table: str = field(default_factory=lambda: _env("PGBM25TABLE", "rag_documents_bm25"))
    pg_connect_timeout: int = field(default_factory=lambda: _env_int("PGCONNECT_TIMEOUT", 5))
    pgvector_ann_enabled: bool = field(default_factory=lambda: _env_bool("PGVECTOR_ANN_ENABLED", True))
    pgvector_ann_type: str = field(default_factory=lambda: _env("PGVECTOR_ANN_TYPE", "hnsw"))
    pgvector_hnsw_m: int = field(default_factory=lambda: _env_int("PGVECTOR_HNSW_M", 16))
    pgvector_hnsw_ef_construction: int = field(default_factory=lambda: _env_int("PGVECTOR_HNSW_EF_CONSTRUCTION", 64))
    pgvector_hnsw_ef_search: int = field(default_factory=lambda: _env_int("PGVECTOR_HNSW_EF_SEARCH", 40))
    pgvector_ivfflat_lists: int = field(default_factory=lambda: _env_int("PGVECTOR_IVFFLAT_LISTS", 64))
    pgvector_ivfflat_probes: int = field(default_factory=lambda: _env_int("PGVECTOR_IVFFLAT_PROBES", 10))

    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openai"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-5.4"))
    openai_request_timeout_seconds: float = field(
        default_factory=lambda: _env_float_multi(("OPENAI_REQUEST_TIMEOUT_SECONDS", "OPENAI_TIMEOUT_SECONDS"), 60.0)
    )
    openai_hard_timeout_seconds: float = field(
        default_factory=lambda: _env_float_multi(("OPENAI_HARD_TIMEOUT_SECONDS", "OPENAI_REQUEST_HARD_TIMEOUT_SECONDS"), 90.0)
    )
    answer_mode: str = field(default_factory=lambda: _env("ANSWER_MODE", "openai"))
    evidence_mode: str = field(default_factory=lambda: _env("EVIDENCE_MODE", "table"))
    prompt_compression_min_tokens: int = field(default_factory=lambda: _env_int("PROMPT_COMPRESSION_MIN_TOKENS", 120))
    runtime_warmup_chat_max_tokens: int = field(default_factory=lambda: _env_int("RUNTIME_WARMUP_CHAT_MAX_TOKENS", 8))
    query_cache_enabled: bool = field(default_factory=lambda: _env_bool("QUERY_CACHE_ENABLED", True))
    query_cache_ttl_seconds: int = field(default_factory=lambda: _env_int("QUERY_CACHE_TTL_SECONDS", 600))
    query_cache_max_entries: int = field(default_factory=lambda: _env_int("QUERY_CACHE_MAX_ENTRIES", 256))
    rerank_cache_enabled: bool = field(default_factory=lambda: _env_bool("RERANK_CACHE_ENABLED", True))
    rerank_cache_ttl_seconds: int = field(default_factory=lambda: _env_int("RERANK_CACHE_TTL_SECONDS", 1800))
    rerank_cache_max_entries: int = field(default_factory=lambda: _env_int("RERANK_CACHE_MAX_ENTRIES", 512))
    prompt_cache_enabled: bool = field(default_factory=lambda: _env_bool("PROMPT_CACHE_ENABLED", True))
    prompt_cache_ttl_seconds: int = field(default_factory=lambda: _env_int("PROMPT_CACHE_TTL_SECONDS", 1800))
    prompt_cache_max_entries: int = field(default_factory=lambda: _env_int("PROMPT_CACHE_MAX_ENTRIES", 256))
    batch_query_max_concurrency: int = field(default_factory=lambda: _env_int("BATCH_QUERY_MAX_CONCURRENCY", 8))
    monitor_latency_alert_ms: int = field(default_factory=lambda: _env_int("MONITOR_LATENCY_ALERT_MS", 8000))
    min_score: float = field(default_factory=lambda: _env_float("MIN_SCORE", 0.15))
    retrieval_profile: str = field(default_factory=lambda: _env("RETRIEVAL_PROFILE", "baseline_v1"))
    retrieval_mode: str = field(default_factory=lambda: _env("RETRIEVAL_MODE", "hybrid"))
    retrieval_strategy: str = field(default_factory=lambda: _env("RETRIEVAL_STRATEGY", "weighted_hybrid"))
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    lexical_backend: str = field(default_factory=lambda: _env("LEXICAL_BACKEND", "ilike"))
    chunking_strategy: str = field(default_factory=lambda: _env("CHUNKING_STRATEGY", "fixed_char"))
    parent_chunk_size: int = field(default_factory=lambda: _env_int("PARENT_CHUNK_SIZE", 2400))
    parent_chunk_overlap: int = field(default_factory=lambda: _env_int("PARENT_CHUNK_OVERLAP", 240))
    query_rewrite_mode: str = field(default_factory=lambda: _env("QUERY_REWRITE_MODE", "single_rewrite"))
    evidence_gate_enabled: bool = field(default_factory=lambda: _env_bool("EVIDENCE_GATE_ENABLED", True))
    evidence_gate_min_items: int = field(default_factory=lambda: _env_int("EVIDENCE_GATE_MIN_ITEMS", 1))
    evidence_gate_min_rerank_score: float = field(default_factory=lambda: _env_float("EVIDENCE_GATE_MIN_RERANK_SCORE", 0.15))
    evidence_gate_min_score_margin: float = field(default_factory=lambda: _env_float("EVIDENCE_GATE_MIN_SCORE_MARGIN", 0.0))
    evidence_gate_min_entity_match_rate: float = field(default_factory=lambda: _env_float("EVIDENCE_GATE_MIN_ENTITY_MATCH_RATE", 0.5))
    hybrid_vector_weight: float = field(default_factory=lambda: _env_float("HYBRID_VECTOR_WEIGHT", 0.65))
    hybrid_keyword_weight: float = field(default_factory=lambda: _env_float("HYBRID_KEYWORD_WEIGHT", 0.35))
    reranker_enabled: bool = field(default_factory=lambda: _env_bool("RERANKER_ENABLED", True))
    reranker_provider: str = field(default_factory=lambda: _env("RERANKER_PROVIDER", "flagembedding"))
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3"))
    reranker_top_n: int = field(default_factory=lambda: _env_int("RERANKER_TOP_N", 8))

    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "bge_m3"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-m3"))
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 1024))
    bge_m3_use_fp16: str = field(default_factory=lambda: _env("BGE_M3_USE_FP16", "auto"))
    bge_m3_batch_size: int = field(default_factory=lambda: _env_int("BGE_M3_BATCH_SIZE", 8))
    bge_m3_max_length: int = field(default_factory=lambda: _env_int("BGE_M3_MAX_LENGTH", 8192))

    def resolved_embedding_model(self) -> str:
        if self.embedding_provider != "bge_m3":
            return self.embedding_model
        return _resolve_repo_relative_path(self.embedding_model)

    def resolved_reranker_model(self) -> str:
        if self.reranker_provider != "flagembedding":
            return self.reranker_model
        return _resolve_repo_relative_path(self.reranker_model)
