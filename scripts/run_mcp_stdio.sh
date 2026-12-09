#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVER="${ROOT_DIR}/.venv/bin/work-memory-query"

if [[ ! -x "${SERVER}" ]]; then
  echo "Missing ${SERVER}" >&2
  echo "Run:" >&2
  echo "  python3 -m venv \"${ROOT_DIR}/.venv\"" >&2
  echo "  \"${ROOT_DIR}/.venv/bin/pip\" install -r \"${ROOT_DIR}/requirements/query.txt\"" >&2
  echo "  \"${ROOT_DIR}/.venv/bin/pip\" install --no-deps -e \"${ROOT_DIR}\"" >&2
  echo "(requirements/query.txt is the pinned lockfile)" >&2
  exit 1
fi

export QUERY_MODE="${QUERY_MODE:-mcp-stdio}"
export OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
export QDRANT_HOST="${QDRANT_HOST:-localhost}"
export QDRANT_PORT="${QDRANT_PORT:-6333}"
export QDRANT_COLLECTION="${QDRANT_COLLECTION:-meetings}"
export OLLAMA_EMBED_MODEL="${OLLAMA_EMBED_MODEL:-qwen3-embedding:4b}"
export OLLAMA_RERANK_MODEL="${OLLAMA_RERANK_MODEL:-dengcao/Qwen3-Reranker-4B:Q5_K_M}"
export EMBED_DIMENSIONS="${EMBED_DIMENSIONS:-1024}"

exec "${SERVER}"
