# Changelog

## 2.0.0 — 2026-12-09

Restructuring release: new name, new layout, a new MCP transport, search
across sources and scoped to a space. Ranking inside one source is unchanged.

### Breaking

- **Name.** The project is now Work Memory (was Meeting Memory): it covers
  meetings and documentation. The package is `work_memory`, the commands
  `work-memory-ingest` and `work-memory-query`.
- **Page identifiers.** The id of a Confluence or Notion page now includes
  the name of its export folder, so two exports that both contain
  `index.html` no longer overwrite each other. Drop and re-ingest those two
  collections once (see "Upgrading from 1.x" in the README). Meetings are not
  affected.
- **Commands.** `python ingestion/main.py` and `python query/main.py` are
  replaced by the two commands above, installed with the package.
- **MCP transport.** The networked endpoint speaks Streamable HTTP at `/mcp`
  (`QUERY_MODE=mcp-http`). The SSE transport and `QUERY_MODE=mcp-sse` are
  removed. stdio is unchanged.
- **Listening address.** The servers listen on `127.0.0.1` by default. The
  container images set `MCP_HOST` / `REST_HOST` to `0.0.0.0`.
- **MCP `get_*` tools** return a tool error for an unknown id instead of
  `null`.
- **Listed meetings** expose how they were ingested as `origin` (was
  `source`); every search hit now has a `source` naming its source.
- **Action items** carry `due_date` only; the duplicate `deadline` key is no
  longer written (it is still read from existing points).

### Added

- `search_knowledge` (MCP) and `GET /api/knowledge/search` (REST): one search
  across every source, one ranked list.
- Optional Bearer key on the MCP HTTP endpoint (`MCP_API_KEY`).
- REST endpoints for Confluence and Notion pages (`/api/documents/...`).
- Date filters on document search and listing.
- Spaces: every Confluence or Notion page stores the name of its export
  folder, and document search and listing can be scoped to one space
  (`space`, matched without case, partial names accepted, unknown or
  ambiguous names answered with the list of spaces).
- MCP tools declare themselves read-only.

### Changed

- **Reranking** scores the first two chunks of each meeting or page before
  any further chunk of the same one: a long meeting no longer takes every
  rerank slot. Same number of rerank calls.
- **Server instructions** say how to read `rerank_score` and ask the calling
  model to rephrase a query whose best result is weak.

- One package, `work_memory`, in three layers (`core`, `ingestion`,
  `query`), declared in `pyproject.toml` with one extra and one generated
  lockfile per service.
- One configuration module reads and validates every environment variable; a
  malformed value stops the command at startup and names the variable.
- LLM output is validated by a Pydantic model before it is stored. The REST
  API publishes the schema of its results; MCP results leave out the fields
  that do not apply.
- One HTML export parser for Confluence and Notion.
- The search engine is generic over sources (`KnowledgeSearch`).
- `CONFLUENCE_EXPORT_DIR` / `NOTION_EXPORT_DIR` are now the default folder of
  the corresponding ingest command (they were documented but unused).
- Container images run as an unprivileged user; the ingestion image embeds
  the tokenizer vocabulary; the query container has a health check.
- CI adds a type check (mypy) and a coverage floor.

### Fixed

- Ingesting one export folder no longer prunes the pages of another.
- The LLM API key is passed per call and never written to the process
  environment; a fallback on another provider no longer receives the primary
  provider's endpoint and key.
- A malformed date filter is a client error (HTTP 422, MCP tool error)
  instead of a server error.
- The reranker's first call no longer consumes the time budget of the others
  while the model loads.
- Embedding calls retry transient failures and fail at once on the others.
- A long speaker turn split into several chunks keeps its speaker label.
- Sync state files are always replaced atomically.

## 1.x — from 2026-07

Initial versions: Granola sync, LLM extraction, hybrid search with
reranking, MCP and REST servers, Confluence and Notion export ingestion.
