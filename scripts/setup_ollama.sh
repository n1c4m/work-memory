#!/bin/bash
# Setup Ollama with qwen3-embedding:4b for Work Memory.
# Run this once before starting the Docker services.

set -e

EMBED_MODEL="qwen3-embedding:4b"
# Community-published Qwen3-Reranker-4B (quantized, ~2.5GB).
# Note: Ollama does not yet have a native /api/rerank endpoint — the query
# service will call this model via /api/generate and fall back to vector
# ordering automatically if the model is unavailable.
RERANK_MODEL="dengcao/Qwen3-Reranker-4B:Q5_K_M"

echo "=== Work Memory — Ollama Setup ==="

# Check if Ollama is installed
if ! command -v ollama &>/dev/null; then
    echo "ERROR: Ollama not found. Install it from https://ollama.com"
    echo "   brew install ollama  (or download from website)"
    exit 1
fi

echo "Ollama found: $(ollama --version)"

# Check if Ollama is running
if ! curl -s http://localhost:11434/api/tags &>/dev/null; then
    echo "Starting Ollama..."
    ollama serve &
    sleep 3
fi

echo "Ollama is running"

# ── Embedding model (required) ─────────────────────────────────────────────
echo ""
echo "Pulling $EMBED_MODEL (~2.5GB)..."
ollama pull "$EMBED_MODEL"

# Verify with a test embedding
echo "Testing embedding..."
RESULT=$(curl -s http://localhost:11434/api/embed \
    -d "{\"model\": \"$EMBED_MODEL\", \"input\": \"test\"}" \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print(len(d['embeddings'][0]))")

echo "Embedding model ready — native dimensions: $RESULT"
echo "Configured to use 1024 dims (set EMBED_DIMENSIONS in .env to change)"

# ── Reranker model (optional — query service falls back gracefully) ─────────
echo ""
echo "Pulling $RERANK_MODEL (~2.5GB)  [optional, skip with Ctrl+C if slow]..."
if ollama pull "$RERANK_MODEL"; then
    echo "Reranker model ready ✓"
else
    echo "⚠  Reranker pull failed — query service will use vector order as fallback."
    echo "   Re-run:  ollama pull $RERANK_MODEL"
fi

echo ""
echo "=== Setup Complete ==="
echo "Models loaded:"
echo "  Embeddings : $EMBED_MODEL"
echo "  Reranker   : $RERANK_MODEL"
echo ""
echo "Next: cp .env.example .env && edit .env with your API keys"
echo "Then: docker compose up"
