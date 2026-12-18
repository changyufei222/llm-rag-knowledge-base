#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SCHEMA_DIR="${1:-<local_path_removed>"
LIMIT="${LIMIT:-}"
BATCH_SIZE="${BATCH_SIZE:-1}"
VENV_PY="$REPO_ROOT/.venv_wsl_rag/bin/python"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Missing WSL rag venv: $VENV_PY"
  exit 1
fi

export PYTHONPATH="$REPO_ROOT/.venv_wsl_rag/lib/python3.12/site-packages:$REPO_ROOT/src"
export PGHOST="${PGHOST:-127.0.0.1}"
export PGPORT="${PGPORT:-5432}"
export PGDATABASE="${PGDATABASE:-ragkb}"
export PGUSER="${PGUSER:-ragkb}"
export PGPASSWORD="${PGPASSWORD:-ragkb}"
export PGTABLE="${PGTABLE:-rag_documents_bge_m3}"
export PGCONNECT_TIMEOUT="${PGCONNECT_TIMEOUT:-5}"
export EMBEDDING_PROVIDER="${EMBEDDING_PROVIDER:-bge_m3}"
export EMBEDDING_MODEL="${EMBEDDING_MODEL:-<local_path_removed>"
export EMBEDDING_DIM="${EMBEDDING_DIM:-1024}"
export ANSWER_MODE="${ANSWER_MODE:-openai}"
export EVIDENCE_MODE="${EVIDENCE_MODE:-none}"
export RETRIEVAL_MODE="${RETRIEVAL_MODE:-hybrid}"
export RERANKER_ENABLED="${RERANKER_ENABLED:-1}"
export BGE_M3_USE_FP16="${BGE_M3_USE_FP16:-auto}"
export BGE_M3_BATCH_SIZE="${BGE_M3_BATCH_SIZE:-8}"
export BGE_M3_MAX_LENGTH="${BGE_M3_MAX_LENGTH:-8192}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

if [[ -f <local_path_removed>; then
  export OPENAI_API_KEY="${OPENAI_API_KEY:-$(grep '^OPENAI_API_KEY=' <local_path_removed>| head -n1 | cut -d= -f2-)}"
  export BASE_URL="${BASE_URL:-$(grep '^BASE_URL=' <local_path_removed>| head -n1 | cut -d= -f2-)}"
  export OPENAI_BASE_URL="${OPENAI_BASE_URL:-$(grep '^OPENAI_BASE_URL=' <local_path_removed>| head -n1 | cut -d= -f2-)}"
fi

cd "$REPO_ROOT"

if [[ -n "$LIMIT" ]]; then
  "$VENV_PY" -m ragkb.cli ingest --input "$SCHEMA_DIR" --limit "$LIMIT" --batch-size "$BATCH_SIZE"
else
  "$VENV_PY" -m ragkb.cli ingest --input "$SCHEMA_DIR" --batch-size "$BATCH_SIZE"
fi
