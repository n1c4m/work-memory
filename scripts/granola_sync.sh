#!/usr/bin/env bash
#
# One-shot Granola sync via the official public API.
#
# Uses the Granola public API (GRANOLA_API_KEY in .env).
#
# Usage:
#   ./scripts/granola_sync.sh              # incremental sync
#   ./scripts/granola_sync.sh --limit 1    # extra args are passed to `sync`
#   ./scripts/granola_sync.sh --full       # re-process the whole folder
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! grep -q '^GRANOLA_API_KEY=grn_' .env 2>/dev/null; then
  echo "ERROR: GRANOLA_API_KEY missing from .env." >&2
  echo "Create a key in Granola: Settings → Connectors → API keys" >&2
  exit 1
fi

echo "==> Running ingestion sync (official Granola API)"
exec docker compose run --rm --remove-orphans ingestion sync "$@"
