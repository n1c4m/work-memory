# Work Memory — notes for coding agents

A personal, multi-source knowledge system: meetings (Granola), Confluence and
Notion HTML exports, indexed in Qdrant and served over MCP and REST. The
README explains the architecture, the design decisions and the limits; read
it first. This file holds what an agent needs to change the code safely.

## Commands

```bash
# Dev environment (Python 3.12)
uv venv --python 3.12 .venv-dev
uv pip install --python .venv-dev/bin/python -r requirements/dev.txt
uv pip install --python .venv-dev/bin/python --no-deps -e .

# The three checks CI runs, plus lockfile freshness (.github/workflows/ci.yml)
.venv-dev/bin/ruff check .
.venv-dev/bin/mypy
.venv-dev/bin/pytest -q --cov --cov-fail-under=80

# After changing dependencies in pyproject.toml, regenerate the lockfiles
uv pip compile --universal --python-version 3.12 pyproject.toml --extra ingestion -o requirements/ingestion.txt
uv pip compile --universal --python-version 3.12 pyproject.toml --extra query -o requirements/query.txt
uv pip compile --universal --python-version 3.12 pyproject.toml --all-extras -o requirements/dev.txt

# Run
docker compose up -d qdrant && docker compose up query
docker compose run --rm ingestion sync          # also: status, reingest <id>, health
./scripts/run_mcp_stdio.sh                      # MCP over stdio, outside Docker
```

Tests need no service: fake embedder, in-memory Qdrant, mocked HTTP.

## Layout and rules

One package, `src/work_memory/`, in three layers. `ingestion` and `query`
depend on `core`, never on each other.

- `core/` — `config.py`, embedder, BM25 sparse encoder, `SourceSpec`s, Qdrant
  store, shared models.
- `ingestion/` — `cli.py` (`work-memory-ingest`), `granola.py`,
  `html_export.py`, `extractor.py`, `chunker.py`, `pipeline.py`, `sync.py` /
  `export_sync.py`, `state.py`.
- `query/` — `server.py` (`work-memory-query`), `search.py`
  (`KnowledgeSearch`), `rerank.py`, `mcp_server.py`, `rest_api.py`.

Rules that the code relies on:

- **Configuration**: `core/config.py` is the only reader of `os.environ`. A
  new variable goes there, into `.env.example`, and fails with a
  `ConfigError` that names it.
- **Types**: Pydantic at the boundaries only (`Extraction.from_llm` for LLM
  output, `query/models.py` for what REST and MCP return); frozen dataclasses
  between modules; plain dicts inside the search engine.
- **A new source** is a `SourceSpec` in `core/sources.py` plus a loader that
  returns `Page`s. Nothing in `query/` should need to know about it.
- **Broad `except`** needs a `# noqa: BLE001` with the reason. Logging is
  %-style.
- **MCP tools are read-only.** A caller's mistake (unknown id, unknown space,
  malformed date) is a `ToolError` with a message the model can act on,
  never an empty result.
- fastmcp is held at 3.x (4.x not validated).

## Qdrant schema (v2)

- Named dense vector `dense` (cosine) and sparse vector `bm25` (IDF modifier).
- Payload indexes: the id field (`meeting_id` / `doc_id`), `chunk_type`,
  `source`, `space` (keyword), `date` (datetime: ordering and range filters).
- One `summary` point per entity, plus content points (`raw`, `notes`). A
  meeting's summary payload also holds the full transcript and the Granola
  notes; both are excluded from search payloads.
- Point ids are deterministic. Re-ingestion upserts, then deletes stale points.
- v1 collections (one unnamed vector) stay readable, dense-only. Ingestion
  refuses to write to them: `drop-collections`, then re-ingest.
- A page id is a hash of the export folder name and the page path inside it.
  The folder name is also the page's `space`.

## Search pipeline

Query embedding (Qwen3 query instruction) and BM25 terms → Qdrant hybrid
query (RRF, optional date and space filters) → about 30 candidates → rerank
the head (`RERANK_CANDIDATES`, 12) → at most `MAX_RESULTS_PER_ENTITY` hits
per meeting or page → `top_k`.

- The rerank head takes the first chunks of each entity before any further
  chunk of the same one (`KnowledgeSearch._rerank_head`).
- The reranker is Qwen3-Reranker through Ollama `/api/generate` in raw mode,
  with the official prompt; the score is P(yes) from logprobs. Calls are
  concurrent under a wall-clock budget (`RERANK_BUDGET_S`); a candidate left
  unscored keeps its retrieval order after the scored ones.
- A multi-source search interleaves the sources by rank before reranking:
  fused scores from two collections are not comparable.

## Extraction (meetings only)

- Through LiteLLM. No temperature is sent (current Claude and GPT models
  reject a non-default one). `extra_body` is not forwarded by LiteLLM, so
  provider-side refusal fallbacks cannot be used: the fallback model is
  handled here.
- The prompt carries the meeting date (relative deadlines are resolved), the
  note owner, and the in-person caveat: "Me:" is the owner's microphone,
  which also captures people in the room. The owner may share a first name
  with an attendee: never write the owner by first name alone.
- `EXTRACTION_CONTEXT` injects free text into the prompt. Use full names
  only; a vague hint measurably degraded attribution.
- Errors: transient → three attempts, then `failed` (retried at the next
  sync). Budget, authentication, unknown model → `FatalExtractionError`, the
  sync aborts. Refusal → one retry on `LLM_FALLBACK_MODEL`, then `refused`.
  A truncated output is an error and is never stored.
- The cache key is a hash of `PROMPT_VERSION`, the model and the full prompt.
  Bump `PROMPT_VERSION` when the prompt's meaning changes.

## Granola

- Official public API, read-only, Bearer key. It only returns notes that
  have a generated summary and a transcript. Rate limits: 25 burst, 5
  requests per second; the client throttles and retries on 429.
- The whole folder is listed at every sync; state is per note
  (`data/.sync_state.json`). A note is processed when new, when `updated_at`
  changed, or when it failed before.
- `GRANOLA_FOLDER` matches a folder name. If it cannot be resolved the sync
  aborts; it never falls back to ingesting everything.
- Pruning only removes `source=granola` points, and is skipped when the
  listing comes back empty.

## HTML exports

- One parser for Confluence and Notion (`html_export.py`); an `ExportFormat`
  holds what differs. No LLM: pages are chunked and embedded directly.
- State files hold a content hash per page; unchanged pages are skipped.
  Pruning is scoped to the export folder being ingested and is skipped on
  capped runs (`--max-files`).
