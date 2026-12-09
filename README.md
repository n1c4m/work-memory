# Work Memory

A personal, multi-source knowledge system. It indexes what a working week produces (meeting transcripts from Granola, Confluence pages, Notion pages) and lets any assistant search it: Claude over MCP, ChatGPT or a script over REST. Ask what was decided, who owns an action, or where a process is documented, and get the passage back with its source.

Each source is one specification and one parser on top of a shared pipeline (see [Architecture](#architecture)).

## Quick Start

### Prerequisites

- **Docker Desktop** (with Compose)
- **Ollama** — [ollama.com](https://ollama.com)
- An API key for one of: OpenAI, Anthropic, or Mistral (for transcript extraction)

### Setup

```bash
# 1. Install the embedding model
./scripts/setup_ollama.sh

# 2. Configure environment
cp .env.example .env
# Edit .env with your LLM API key and Granola API key (grn_...)

# 3. Start services
docker compose up -d
```

### Ingest

```bash
# From Granola — official public API (GRANOLA_API_KEY in .env)
./scripts/granola_sync.sh

# Or directly:
docker compose run --rm ingestion sync                      # new / changed / failed notes
docker compose run --rm ingestion sync --full               # re-process the whole folder
docker compose run --rm ingestion status                    # last run + failed notes
docker compose run --rm ingestion reingest not_XXXX         # force one note

# From a local file
docker compose run --rm ingestion ingest-file /app/data/transcripts/my-meeting.txt

# From a Confluence HTML export: one folder per space, named after it.
# The folder name becomes the pages' space, which a search can be scoped to.
docker compose run --rm ingestion ingest-confluence /app/data/Atlas_Home
docker compose run --rm ingestion ingest-confluence /app/data/Borealis_Docs

# From a Notion HTML export folder (default: NOTION_EXPORT_DIR)
docker compose run --rm ingestion ingest-notion /app/data/Team_Notion

# One page of an export (--root: the export folder it belongs to)
docker compose run --rm ingestion ingest-notion-file /app/data/Team_Notion/team/some-page.html --root /app/data/Team_Notion
```

### Query

**REST API** (for ChatGPT or any HTTP client):
```bash
curl "http://localhost:8081/api/search?q=what+did+we+decide+about+the+API"
```

**MCP**: stdio for Claude Desktop (see [Claude Desktop Setup (stdio)](#claude-desktop-setup-stdio)), Streamable HTTP for the others (see [MCP over HTTP](#mcp-over-http)).

## Architecture

```
Ollama (native on Mac)         ← embeddings (qwen3-embedding:4b)
       ↑
┌──────┴─────────────────────────────────┐
│  Docker Compose                         │
│                                         │
│  Ingestion    Query Service    Qdrant   │
│  Service      ├── MCP :8080   :6333    │
│               └── REST :8081           │
└─────────────────────────────────────────┘
```

**Ingestion** turns each source into points in Qdrant, one collection per source. Meetings come from the Granola API: an LLM extracts structured data (decisions, action items, topics), the transcript is chunked by speaker turn. Confluence and Notion pages come from HTML exports and are chunked directly, with no LLM. Everything is embedded via Ollama (dense) plus a BM25 sparse vector.

**Query** runs hybrid retrieval (dense + BM25 fused with RRF), reranks the head with Qwen3-Reranker (graded score from logprobs), keeps at most 2 hits per meeting or page, and serves:
- **MCP** (port 8080, Streamable HTTP at `/mcp`; stdio for Claude Desktop) — for Claude and any MCP client
- **REST** (port 8081) — for ChatGPT Custom GPTs or any HTTP client

Both services are one Python package, `work_memory`, in three layers: `core` (configuration, embedder, BM25 encoder, Qdrant schema), then `ingestion` and `query`, which depend on `core` and never on each other. Each service has its own command, its own dependency lockfile and its own image.

### Adding a source

A source is a `SourceSpec` in `core/sources.py` (collection, id field, which fields a listing and a search hit expose) and something that produces `MeetingNote` or `Page` objects. Storage, hybrid search, reranking and listing are written once against the specification: Notion was added on top of Confluence with one specification and one export format, and both formats share a single HTML parser (`ingestion/html_export.py`).

### How the Granola sync works

Each run lists the whole Granola folder (one request per 30 notes) and compares every note's `updated_at` with `data/.sync_state.json`. A note is processed when it is new, changed, or failed last time, so notes moved into the folder after a run and transient LLM/Ollama failures are picked up automatically. Notes deleted in Granola or moved out of the folder are removed from Qdrant. LLM extractions are cached in `data/extractions/`, so re-indexing does not re-pay the LLM unless the transcript or prompt changed.

## Design decisions

**Search is local.** Embeddings and reranking run on Ollama on the host, and the index is a local Qdrant: a query never calls a third-party service. The embedding model is multilingual, which matters for meetings that mix French and English, and costs nothing per query. Qdrant was chosen over Postgres + pgvector for its small footprint, its ARM64 image and its zero-configuration setup; a managed vector database was ruled out for a single-user tool. Extraction is the one step that is not local (see [Limits](#limits)).

**Three kinds of points per meeting.** A *summary* point holds the LLM extraction (decisions, action items, topics) and answers "what did we decide" directly. *Transcript chunks*, cut on speaker turns, answer "what exactly was said". *Notes chunks* carry the Granola notes. Every chunk is embedded with a context header (title, date, attendees, or page path for documents) so that it matches a query naming the meeting, while the stored text stays the raw chunk.

**Extraction works from the transcript, not from Granola's summary.** Granola writes its own summary of each meeting, with a model and settings this project does not control. The sync therefore fetches the full transcript and runs its own extraction on it: who took part, what was decided, who owns which action. The prompt, the model and its parameters are chosen, versioned and measured here. Granola's notes are still indexed and given to the extraction as secondary material; the transcript is the source of truth.

**Hybrid retrieval.** Dense vectors miss exact matches on proper nouns, acronyms and product names, which is most of what people search for in meeting notes. A BM25 sparse vector covers them, fused with the dense results by reciprocal rank fusion inside Qdrant. The sparse encoder is a small dependency-free module: no stemming, accents folded, IDF computed server-side.

**A graded reranker.** The reranker generates one token and the score is P(yes) / (P(yes) + P(no)) read from the logprobs. An earlier version used the yes/no verdict: ties fell back to vector order and reranking changed almost nothing. Only the head of the list is reranked, because each call is a model forward pass. The first call is made alone and outside the time budget, since after an idle period it pays the model load; the others run concurrently and may not outlive the budget. If the reranker is unavailable, results keep the hybrid order.

**At most two hits per meeting or page**, so one long meeting cannot fill the result list.

**A write never leaves a hole.** Point ids are deterministic (uuid5 of entity and chunk key). Re-ingesting an entity upserts its points, then deletes the stale ones, so the entity is never missing from the index while it is being replaced.

**The sync is built around failure.** State is kept per note, not as a "last sync" watermark: a watermark silently skips notes moved into the folder after a run, notes edited during a run, and every note whose ingestion failed. A note ends in one of five states (`ok`, `failed`, `empty`, `refused`, `deleted`) and a failed note is retried on the next run. Errors that will fail every note the same way (budget, authentication, unknown model) abort the run instead of failing two hundred notes. Deletion has guardrails: an unresolved folder aborts the sync, an empty listing never prunes, a capped export run never prunes, and pruning an export only touches the pages that came from that export folder.

**Extraction is strict and paid once.** The LLM returns a strict JSON schema (JSON mode when the provider rejects schemas). Truncated output is an error and is never stored. A refusal is retried once on a fallback model, then the note is marked `refused` and left alone until it changes. Results are cached on disk, keyed by a hash of the prompt version, the model and the full prompt, so re-indexing after a chunking change does not pay the LLM again; each entry records model, tokens and cost. The prompt carries the meeting date (relative deadlines are resolved to dates) and says who "Me:" is, including the in-person case where one microphone captures several people.

**Model choice.** Extraction runs on Claude Sonnet 5.5 at low reasoning effort. Measured on 2026-10-17 on real meetings: Claude Haiku 5.5 was 15 times cheaper but mis-attributed action items (6 owners left "Unknown" on a one-to-one), and low effort matched high effort at about twice the speed and 25% lower cost, for $0.04 to $0.10 per meeting. These meetings are private, so the measurement cannot be replayed from this repository (see [Limits](#limits)).

**Two MCP transports.** Claude Desktop launches the server natively over stdio. Networked clients use Streamable HTTP on port 8080, the transport of the current MCP specification; the earlier SSE transport, which the specification retired, was removed in version 2. Over HTTP the endpoint takes a Bearer key (`MCP_API_KEY`), compared in constant time like the REST key.

**Breadth before depth in reranking.** A rerank call is a forward pass of a language model, so only the head of the retrieved candidates is scored (twelve by default), and a result list keeps at most two passages per meeting or page. Taken in retrieval order, that head can be filled by the chunks of one long meeting: ten of the twelve calls then score passages that are discarded anyway, and the meeting that holds the answer, a few ranks further down, is never scored. The head is therefore built with the first two chunks of each meeting or page, in retrieval order; further chunks only take the slots that are left. Same number of calls, more meetings compared.

**One search across sources.** `search_knowledge` queries every source and returns one list. Fused retrieval scores from two collections cannot be compared, because each comes from the ranks inside its own collection. Candidates are therefore interleaved by rank, one source after the other, and the reranker, which scores every passage against the query on the same scale, decides the final order. The per-source tools remain for filtering, listing and reading a whole item.

**The user decides where to look.** Each source keeps its own tools so that "search my meetings" or "search the Confluence documentation of project X" is a scoped search, not a hint to a global one. Inside Confluence and Notion the scope is the *space*: the name of the export folder a page came from, stored on every point and indexed. A flat Confluence export says nothing else about where a page belongs. People say "the Atlas docs", not `Atlas_Home`, so the name is matched without case, exactly first, then as part of a space name. Anything but exactly one match is an error that lists the spaces with their page counts: the calling model corrects itself instead of silently searching the wrong place. The server instructions tell the model not to widen a scoped search on its own.

**Typed at the boundaries.** Data is validated where it enters or leaves the system, and only there. What the LLM returns goes through a Pydantic model before anything is stored (`Extraction.from_llm`): a list sent as a string or an action item without a task is dropped at that point. What the query service returns is a published model: the REST API exposes it in its OpenAPI schema, the MCP tools serialize it without the fields that do not apply to a result. Between the two, modules exchange frozen dataclasses (`MeetingNote`, `Page`). A test fails if a source serves a field its model does not declare.

**One configuration.** Every environment variable is read once, in `core/config.py`, into frozen dataclasses. A malformed value stops the command at startup with the name of the variable, instead of failing in the middle of a run.

**Closed by default.** The servers listen on `127.0.0.1` unless `MCP_HOST` / `REST_HOST` say otherwise; the container images set them to `0.0.0.0` and Docker Compose publishes every port on `127.0.0.1` only. Both API keys are compared in constant time. All ten MCP tools are read-only and declare it (`readOnlyHint`).

## Limits

Security and privacy:

- **Single user.** There are no accounts and no per-document access control: whoever reaches the service can read everything in it.
- **Extraction is not local.** The full transcript and the Granola notes of each meeting are sent to the configured LLM provider. Embedding, reranking and search stay on the machine. Confluence and Notion pages are never sent to an LLM.
- **Authentication is one shared key per port, and it is optional.** Without `MCP_API_KEY` the MCP HTTP endpoint is open, and without `REST_API_KEY` so is the REST API: acceptable on localhost only. Set both before putting a tunnel in front of either port. There is no OAuth flow, so a client that only supports OAuth cannot connect over HTTP.
- **Retrieved text is untrusted input.** Transcripts and pages are returned verbatim to the calling model, and a meeting or a page can contain text written as instructions. The tools are read-only, so the server itself cannot be made to change anything; the exposure is whatever other tools the calling agent holds. Treat results as data.

Evidence of quality:

- **No evaluation set.** The measurements quoted in this README and in code comments were made on private meetings. Nothing here lets a reader reproduce a retrieval or extraction quality figure.
- **Tests run on fakes.** The suite uses a fake embedder, an in-memory Qdrant and mocked HTTP. Nothing in CI calls a real Ollama, a real LLM provider or the Granola API, and the container images are not built there.

Behaviour to know:

- **`get_meeting` returns the full transcript by default**, which can be large for a context window. Pass `include_transcript=false` to get the summary, decisions and notes only.
- **Granola** only returns notes that have a generated summary and a transcript, and its public API requires a Business or Enterprise plan.
- **Confluence and Notion are static HTML exports**, not live connections. A document id is derived from the export folder's name and the page's path inside it: a moved page, or a renamed export folder, is a new document.
- **A space is an export folder, nothing finer.** A Notion export of a whole workspace is one space: a search cannot be scoped to one teamspace inside it. Meetings have no space; a Granola sync reads one folder.
- **A page's date is the modification time of its export file**, not the date the page was last edited in Confluence or Notion. Date filters on documents filter on that.
- **Without the reranker, a multi-source search is only interleaved**: one result per source in turn, not ordered by relevance across sources.
- **Chunk sizes are approximate.** Tokens are counted with `cl100k_base`, not with the embedding model's own tokenizer. `tiktoken` downloads that vocabulary on first use: the ingestion image embeds it, a native install needs the network once.
- **Keyword matching is tuned for English and French** (stop words); other languages rely more on the dense vector.
- **The reranker score is not a confidence.** On the questions tried so far, a first score under 0.5 (default reranker) meant "not stored under these words"; the server instructions tell the calling model to rephrase before concluding. A high score does not mean the passage answers the question: a vague query returns plausible, wrong passages with high scores. No result is dropped on its score.
- **The reranker reads the first 1,200 characters of a passage**, less than most transcript chunks. Widening the window did not improve the questions it was tried on and costs latency; it is left as is until measured on a full question set.
- **Reranking is slow on a laptop**: one to four seconds per candidate on an Apple Silicon Mac, more after an idle period while the model loads.

## API Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/knowledge/search?q=...&source=&top_k=&date_from=&date_to=` | One search across every source (`source` repeatable) |
| `GET /api/search?q=...&top_k=&date_from=&date_to=` | Hybrid search across meetings |
| `GET /api/meetings?limit=&date_from=&date_to=` | List meetings, most recent first |
| `GET /api/meetings/{id}?include_transcript=` | Full meeting details |
| `GET /api/documents/{source}/search?q=...&space=` | Search Confluence or Notion pages (`source`: `confluence`, `notion`), optionally inside one space |
| `GET /api/documents/{source}?space=&limit=&date_from=&date_to=` | List pages, most recent first |
| `GET /api/documents/{source}/{doc_id}` | Full page |
| `GET /api/health` | System health check (no auth) |

OpenAPI spec auto-generated at `/docs`, with the schema of every result.

Ports are bound to `127.0.0.1`. To expose the REST API to ChatGPT, put a tunnel in front of it **and** set `REST_API_KEY` in `.env`: every endpoint except `/api/health` then requires the `X-API-Key` header (GPT builder → Authentication → API Key → Custom header `X-API-Key`).

## Claude Desktop Setup (stdio)

Claude Desktop expects stdio MCP servers. Point it to the query service entrypoint:

First, ensure local Python deps are installed (stdio MCP runs outside Docker):

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements/query.txt   # pinned lockfile
./.venv/bin/pip install --no-deps -e .              # the work-memory-query command
```

```json
{
  "mcpServers": {
    "work-memory": {
      "command": "/bin/bash",
      "args": ["/absolute/path/to/work-memory/scripts/run_mcp_stdio.sh"]
    }
  }
}
```

Then fully restart Claude Desktop and ask:
- `What meetings did I have recently?`
- `Search meetings for Sarah and show top 5 with meeting IDs`
- `Get meeting <meeting_id>`
- `Search Confluence docs for "release process"`
- `List Confluence docs`
- `Search Notion docs for "onboarding process"`
- `List Notion docs`

## MCP over HTTP

Under Docker Compose the `query` container serves MCP over Streamable HTTP at `http://localhost:8080/mcp`. To run it natively instead:

```bash
QUERY_MODE=mcp-http ./.venv/bin/work-memory-query
```

Started this way the server listens on `127.0.0.1`. Set `MCP_API_KEY` to require `Authorization: Bearer <key>` on every request. With Claude Code:

```bash
claude mcp add --transport http work-memory http://localhost:8080/mcp --header "Authorization: Bearer $MCP_API_KEY"
```

## MCP Tools

| Tool | Description |
|---|---|
| `search_knowledge` | One search across every source, optional `sources` and date range; each result names its source |
| `search_meetings` | Hybrid search with optional date range — finds relevant context from past meetings |
| `list_meetings` | Browse meetings, most recent first, optional date range |
| `get_meeting` | Full details, notes and transcript for a specific meeting (`include_transcript=false` to leave the transcript out) |
| `search_confluence_docs` | Search the Confluence documentation only, optionally inside one `space`, optional date range |
| `list_confluence_docs` | List indexed Confluence pages, optionally of one `space` |
| `get_confluence_doc` | Full page: path, headings, text in chunks |
| `search_notion_docs` | Search the Notion documentation only, optionally inside one `space`, optional date range |
| `list_notion_docs` | List indexed Notion pages, optionally of one `space` |
| `get_notion_doc` | Full page: path, headings, text in chunks |

All ten are read-only. An unknown id, an unknown space or a malformed date comes back as a tool error that says what to do, not as an empty result.

## Useful Links

- Qdrant Dashboard: [http://localhost:6333/dashboard](http://localhost:6333/dashboard)
- REST API Docs: [http://localhost:8081/docs](http://localhost:8081/docs)
- Health Check: [http://localhost:8081/api/health](http://localhost:8081/api/health)

## Project Structure

```
├── pyproject.toml              # package, dependencies (extras), ruff, pytest
├── requirements/               # generated lockfiles: ingestion, query, dev
├── docker-compose.yml          # qdrant + ingestion + query, ports on 127.0.0.1
├── docker/                     # one Dockerfile per service
├── .env.example
├── src/work_memory/
│   ├── core/                   # shared by ingestion and query
│   │   ├── config.py           # every environment variable, validated once
│   │   ├── sources.py          # SourceSpec: meetings / confluence / notion
│   │   ├── models.py           # models both sides of the store agree on
│   │   ├── embedder.py         # Ollama embeddings (batched, retries)
│   │   ├── sparse.py           # BM25 sparse encoder (no dependency)
│   │   └── store.py            # Qdrant schema, writes, hybrid search, listing
│   ├── ingestion/
│   │   ├── cli.py              # work-memory-ingest: sync | reingest | status | ingest-* | ...
│   │   ├── models.py           # MeetingNote, Page, Extraction (validated LLM output)
│   │   ├── granola.py          # Granola public API client
│   │   ├── html_export.py      # Confluence / Notion HTML exports → Page
│   │   ├── extractor.py        # LLM structured extraction (+ cache, fallback)
│   │   ├── chunker.py          # line / speaker-turn chunking
│   │   ├── pipeline.py         # meeting / page → Qdrant points
│   │   ├── sync.py             # Granola sync with per-note state
│   │   ├── export_sync.py      # export sync (hash skip, scoped prune)
│   │   └── state.py            # atomic JSON state files
│   └── query/
│       ├── server.py           # work-memory-query: REST and/or MCP (QUERY_MODE)
│       ├── models.py           # what the service returns (REST schema, MCP results)
│       ├── search.py           # hybrid search + rerank + diversity, any source
│       ├── rerank.py           # Qwen3-Reranker via Ollama (logprobs)
│       ├── mcp_server.py       # FastMCP tools (stdio / Streamable HTTP, Bearer key)
│       └── rest_api.py         # FastAPI application (API key auth)
├── tests/                      # pytest: fake embedder, in-memory Qdrant, mocked HTTP
└── scripts/
    ├── granola_sync.sh         # one-shot Granola sync
    ├── run_mcp_stdio.sh        # Claude Desktop MCP stdio launcher
    └── setup_ollama.sh         # one-time Ollama setup
```

## Development

```bash
uv venv --python 3.12 .venv-dev
uv pip install --python .venv-dev/bin/python -r requirements/dev.txt
uv pip install --python .venv-dev/bin/python --no-deps -e .
.venv-dev/bin/ruff check . && .venv-dev/bin/mypy && .venv-dev/bin/pytest -q --cov

# After editing the dependencies in pyproject.toml, regenerate the lockfiles:
uv pip compile --universal --python-version 3.12 pyproject.toml --extra ingestion -o requirements/ingestion.txt
uv pip compile --universal --python-version 3.12 pyproject.toml --extra query -o requirements/query.txt
uv pip compile --universal --python-version 3.12 pyproject.toml --all-extras -o requirements/dev.txt
```

Dependencies are declared once in `pyproject.toml` (extras `ingestion`, `query`, `dev`). The files under `requirements/` are generated, fully pinned, and are what the images and CI install; CI fails if they are out of date.

### Upgrading from 1.x

Version 2 changes the identifier of Confluence and Notion pages (it now includes the export folder) and stores each page's space. Drop and re-ingest those two collections once, one export folder per space; meetings are not affected:

```bash
docker compose run --rm ingestion drop-collections --only confluence --only notion --yes
docker compose run --rm ingestion ingest-confluence /app/data/<space folder>   # once per space
docker compose run --rm ingestion ingest-notion /app/data/<export folder>
```

## License

MIT — see [LICENSE](LICENSE). Changes are listed in [CHANGELOG.md](CHANGELOG.md).
