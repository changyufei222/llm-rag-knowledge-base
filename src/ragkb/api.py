from __future__ import annotations

from contextlib import asynccontextmanager
import hmac
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from ragkb.config import Settings
from ragkb.runtime_warmup import warm_runtime
from ragkb.service import (
    batch_query_knowledge_async,
    bootstrap_runtime_status,
    get_document_chunk,
    ingest_sources,
    index_runtime_status,
    list_available_sources,
    monitoring_runtime_status,
    query_knowledge,
    readiness_report,
    server_status,
)

load_dotenv()

ALLOWED_SUFFIXES = {".csv", ".docx", ".pdf", ".txt", ".md"}
RecordType = Literal["csv", "doc", "docx", "pdf", "text"]
Engine = Literal["direct", "langgraph"]
AnswerMode = Literal["extractive", "openai"]
bearer_scheme = HTTPBearer(auto_error=False)


class SourceSummary(BaseModel):
    source: str
    record_type: str | None = None
    chunk_count: int


class HealthResponse(BaseModel):
    status: str
    pg_host: str
    pg_port: int
    pg_db: str
    pg_table: str
    llm_provider: str
    llm_model: str
    embedding_provider: str
    embedding_model: str
    answer_mode: str
    auth_enabled: bool
    db_probe: dict[str, Any]
    bootstrap: dict[str, Any] = Field(default_factory=dict)
    indexes: dict[str, Any] = Field(default_factory=dict)
    runtime_warmup: dict[str, Any] = Field(default_factory=dict)
    ready: dict[str, Any] = Field(default_factory=dict)
    heat_state: dict[str, Any] = Field(default_factory=dict)
    monitoring: dict[str, Any] = Field(default_factory=dict)


class ReadinessResponse(BaseModel):
    ok: bool
    db_probe: dict[str, Any] = Field(default_factory=dict)
    bootstrap: dict[str, Any] = Field(default_factory=dict)
    indexes: dict[str, Any] = Field(default_factory=dict)
    runtime_warmup: dict[str, Any] = Field(default_factory=dict)


class SourcesResponse(BaseModel):
    count: int
    record_type: str | None = None
    sources: list[SourceSummary]


class ChunkResponse(BaseModel):
    found: bool
    source: str
    chunk_id: str
    content: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    record_type: RecordType | None = None
    filters: list[str] = Field(default_factory=list)
    include_answer: bool = True
    include_evidence: bool = False
    include_reasoning_steps: bool = False
    enable_prompt_compression: bool = False
    enable_online_quality_monitoring: bool = False
    answer_mode: AnswerMode | None = None
    engine: Engine = "langgraph"


class SearchResult(BaseModel):
    source: str | None = None
    chunk_id: str | None = None
    score: float | None = None
    excerpt: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReasoningStep(BaseModel):
    step_type: str
    status: str = "ok"
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    query: str
    record_type: str | None = None
    route: str | None = None
    filters: list[str] = Field(default_factory=list)
    top_k: int
    engine: str
    answer_mode: str
    answer: str | None = None
    result_count: int
    results: list[SearchResult]
    evidence: dict[str, Any] = Field(default_factory=dict)
    reasoning_steps: list[ReasoningStep] = Field(default_factory=list)
    quality_checks: dict[str, Any] = Field(default_factory=dict)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class BatchQueryRequest(BaseModel):
    requests: list[QueryRequest] = Field(default_factory=list)
    max_concurrency: int | None = Field(default=None, ge=1, le=64)


class BatchQueryItemResponse(BaseModel):
    index: int
    ok: bool
    elapsed_ms: float
    queue_wait_ms: float = 0.0
    request: dict[str, Any] = Field(default_factory=dict)
    response: dict[str, Any] | None = None
    error: str | None = None


class BatchQueryResponse(BaseModel):
    count: int
    completed: int
    error_count: int
    max_concurrency: int
    results: list[BatchQueryItemResponse] = Field(default_factory=list)


class IngestPathRequest(BaseModel):
    input_path: str = Field(min_length=1)
    limit: int | None = Field(default=None, ge=1)
    chunk_size: int = Field(default=800, ge=1)
    chunk_overlap: int = Field(default=120, ge=0)
    batch_size: int = Field(default=64, ge=1)


class IngestResponse(BaseModel):
    ok: bool
    input_path: str
    inserted: int
    pg_table: str
    filename: str | None = None


class MonitoringSummaryResponse(BaseModel):
    event_count: int = 0
    alert_count: int = 0
    quality_failure_count: int = 0
    route_counts: dict[str, int] = Field(default_factory=dict)
    query_cache_hit_count: int = 0
    latency_ms: dict[str, float] = Field(default_factory=dict)
    alert_types: dict[str, int] = Field(default_factory=dict)
    event_sink: str | None = None
    alert_sink: str | None = None


def _cors_origins() -> list[str]:
    raw = os.getenv("RAGKB_API_CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [item.strip() for item in raw.split(",") if item.strip()]


def _settings() -> Settings:
    return Settings()


def _api_startup_warmup_enabled() -> bool:
    return os.getenv("RAGKB_API_WARMUP_ENABLED", "1") == "1"


def _path_ingest_enabled() -> bool:
    return os.getenv("RAGKB_ALLOW_LOCAL_PATH_INGEST", "0") == "1"


def _api_token() -> str:
    return os.getenv("RAGKB_API_TOKEN", "").strip()


def _require_api_token(credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme)) -> None:
    expected = _api_token()
    if not expected:
        return
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Missing bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not hmac.compare_digest(credentials.credentials, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def create_app() -> FastAPI:
    cors_origins = _cors_origins()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime_warmup = None
        if _api_startup_warmup_enabled():
            app.state.runtime_warmup = warm_runtime(
                _settings(),
                force=True,
                include_reranker=True,
                include_llm=True,
            )
        yield

    app = FastAPI(
        title="RAG Knowledge Base API",
        version="0.1.0",
        description="HTTP API for ingesting, searching, and answering against the llm-rag-knowledge-base.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=cors_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/", tags=["system"])
    def root() -> dict[str, str]:
        return {
            "name": "ragkb-api",
            "docs": "/docs",
            "health": "/health",
            "ready": "/ready",
        }

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> dict[str, Any]:
        return server_status(_settings(), runtime_warmup=getattr(app.state, "runtime_warmup", None))

    @app.get("/ready", response_model=ReadinessResponse, tags=["system"])
    def ready() -> dict[str, Any]:
        return readiness_report(_settings(), runtime_warmup=getattr(app.state, "runtime_warmup", None))

    def sources_handler(record_type: RecordType | None = None, limit: int = 100) -> dict[str, Any]:
        if limit < 1 or limit > 1000:
            raise HTTPException(status_code=400, detail="limit must be between 1 and 1000")
        return list_available_sources(_settings(), record_type=record_type, limit=limit)

    def chunk_handler(source: str, chunk_id: str) -> dict[str, Any]:
        return get_document_chunk(_settings(), source=source, chunk_id=chunk_id)

    def query_handler(payload: QueryRequest) -> dict[str, Any]:
        try:
            return query_knowledge(
                settings=_settings(),
                query=payload.query,
                top_k=payload.top_k,
                record_type=payload.record_type,
                filters=payload.filters,
                include_answer=payload.include_answer,
                include_evidence=payload.include_evidence,
                include_reasoning_steps=payload.include_reasoning_steps,
                enable_prompt_compression=payload.enable_prompt_compression,
                enable_online_quality_monitoring=payload.enable_online_quality_monitoring,
                answer_mode=payload.answer_mode,
                engine=payload.engine,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    async def batch_query_handler(payload: BatchQueryRequest) -> dict[str, Any]:
        if not payload.requests:
            raise HTTPException(status_code=400, detail="requests must contain at least one query")
        request_payloads = [
            {
                "query": item.query,
                "top_k": item.top_k,
                "record_type": item.record_type,
                "filters": item.filters,
                "include_answer": item.include_answer,
                "include_evidence": item.include_evidence,
                "include_reasoning_steps": item.include_reasoning_steps,
                "enable_prompt_compression": item.enable_prompt_compression,
                "enable_online_quality_monitoring": item.enable_online_quality_monitoring,
                "answer_mode": item.answer_mode,
                "engine": item.engine,
            }
            for item in payload.requests
        ]
        return await batch_query_knowledge_async(
            settings=_settings(),
            requests=request_payloads,
            max_concurrency=payload.max_concurrency,
        )

    def monitoring_summary_handler() -> dict[str, Any]:
        return monitoring_runtime_status()

    def ingest_path_handler(payload: IngestPathRequest) -> dict[str, Any]:
        if not _path_ingest_enabled():
            raise HTTPException(
                status_code=403,
                detail="Local path ingest is disabled. Set RAGKB_ALLOW_LOCAL_PATH_INGEST=1 for trusted environments.",
            )
        input_path = Path(payload.input_path)
        if not input_path.exists():
            raise HTTPException(status_code=404, detail=f"Input path does not exist: {input_path}")
        try:
            return ingest_sources(
                settings=_settings(),
                input_path=str(input_path),
                limit=payload.limit,
                chunk_size=payload.chunk_size,
                chunk_overlap=payload.chunk_overlap,
                batch_size=payload.batch_size,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    async def ingest_upload_handler(
        file: UploadFile = File(...),
        limit: int | None = Form(default=None),
        chunk_size: int = Form(default=800),
        chunk_overlap: int = Form(default=120),
        batch_size: int = Form(default=64),
    ) -> dict[str, Any]:
        filename = Path(file.filename or "upload.bin").name
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {suffix or 'unknown'}. Allowed: {', '.join(sorted(ALLOWED_SUFFIXES))}",
            )
        if limit is not None and limit < 1:
            raise HTTPException(status_code=400, detail="limit must be >= 1")
        if chunk_size < 1 or chunk_overlap < 0 or batch_size < 1:
            raise HTTPException(status_code=400, detail="Invalid chunk or batch parameters")

        with tempfile.TemporaryDirectory(prefix="ragkb-upload-") as temp_dir:
            temp_path = Path(temp_dir) / filename
            with temp_path.open("wb") as handle:
                shutil.copyfileobj(file.file, handle)
            await file.close()
            try:
                result = ingest_sources(
                    settings=_settings(),
                    input_path=str(temp_path),
                    limit=limit,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    batch_size=batch_size,
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc

        result["filename"] = filename
        return result

    protected_router = APIRouter(dependencies=[Depends(_require_api_token)])
    v1_router = APIRouter(prefix="/api/v1", dependencies=[Depends(_require_api_token)])

    for router in (protected_router, v1_router):
        router.add_api_route(
            "/sources",
            sources_handler,
            methods=["GET"],
            response_model=SourcesResponse,
            tags=["knowledge"],
        )
        router.add_api_route(
            "/chunks",
            chunk_handler,
            methods=["GET"],
            response_model=ChunkResponse,
            tags=["knowledge"],
        )
        router.add_api_route(
            "/query",
            query_handler,
            methods=["POST"],
            response_model=QueryResponse,
            tags=["knowledge"],
        )
        router.add_api_route(
            "/query/batch",
            batch_query_handler,
            methods=["POST"],
            response_model=BatchQueryResponse,
            tags=["knowledge"],
        )
        router.add_api_route(
            "/monitoring/summary",
            monitoring_summary_handler,
            methods=["GET"],
            response_model=MonitoringSummaryResponse,
            tags=["system"],
        )
        router.add_api_route(
            "/ingest/path",
            ingest_path_handler,
            methods=["POST"],
            response_model=IngestResponse,
            tags=["ingest"],
        )
        router.add_api_route(
            "/ingest/upload",
            ingest_upload_handler,
            methods=["POST"],
            response_model=IngestResponse,
            tags=["ingest"],
        )

    v1_router.add_api_route(
        "/health",
        health,
        methods=["GET"],
        response_model=HealthResponse,
        tags=["system"],
    )
    app.include_router(protected_router)
    app.include_router(v1_router)

    return app


app = create_app()


def run() -> None:
    import uvicorn

    uvicorn.run(
        "ragkb.api:app",
        host=os.getenv("RAGKB_API_HOST", "0.0.0.0"),
        port=int(os.getenv("RAGKB_API_PORT", "8000")),
        reload=os.getenv("RAGKB_API_RELOAD", "0") == "1",
    )
