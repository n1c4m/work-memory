"""
REST API — the knowledge base over HTTP (ChatGPT Custom GPTs, scripts).

Endpoints:
  GET /api/knowledge/search?q=...&source=meetings&source=notion   every source
  GET /api/search?q=...&top_k=5&date_from=...&date_to=...          meetings
  GET /api/meetings?limit=20&date_from=...&date_to=...
  GET /api/meetings/{meeting_id}?include_transcript=true
  GET /api/documents/{source}/search?q=...&space=...   source: confluence | notion
  GET /api/documents/{source}?limit=20&space=...
  GET /api/documents/{source}/{doc_id}
  GET /api/health                     (no auth)
  GET /openapi.json                   (auto-generated, for the GPT builder)

Auth: when REST_API_KEY is set, every /api/* endpoint except /api/health
requires the `X-API-Key` header (configure it as "API Key / Custom header"
in the GPT builder). Without REST_API_KEY the API is open — only acceptable
while it is bound to localhost.
"""

from __future__ import annotations

import logging
import secrets
from enum import StrEnum
from importlib.metadata import version

from fastapi import Depends, FastAPI, HTTPException, Query, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from work_memory.core import MEETINGS, SOURCES, Settings, get_settings
from work_memory.core.store import InvalidDateError
from work_memory.query.models import (
    Document,
    DocumentHit,
    DocumentSummary,
    Health,
    Meeting,
    MeetingHit,
    MeetingSummary,
)
from work_memory.query.search import KnowledgeSearch, UnknownSpaceError

logger = logging.getLogger(__name__)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class SourceName(StrEnum):
    meetings = "meetings"
    confluence = "confluence"
    notion = "notion"


class DocumentSource(StrEnum):
    confluence = "confluence"
    notion = "notion"


Q = Query(..., description="Natural language search query")
TOP_K = Query(5, ge=1, le=50, description="Number of results (after reranking)")
DATE_FROM = Query(None, description="Start date, inclusive (ISO)")
DATE_TO = Query(None, description="End date, inclusive (ISO)")
SOURCE = Query(None, description="Restrict to these sources, repeatable (default: all)")
SPACE = Query(
    None,
    description="Restrict to one space (an export folder); a partial, case-insensitive name is enough",
)


def create_app(settings: Settings | None = None, search: KnowledgeSearch | None = None) -> FastAPI:
    """Build the application. The search engine is created on first use
    unless one is given (shared with the MCP server, or a fake in tests)."""
    settings = settings or get_settings()
    api_key = settings.server.rest_api_key
    if not api_key:
        logger.warning("REST_API_KEY is not set — REST API is unauthenticated")

    engine: list[KnowledgeSearch] = [search] if search else []

    def get_search() -> KnowledgeSearch:
        if not engine:
            engine.append(KnowledgeSearch(settings))
        return engine[0]

    def require_api_key(key: str | None = Security(api_key_header)) -> None:
        if api_key and not (key and secrets.compare_digest(key, api_key)):
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    app = FastAPI(
        title="Work Memory API",
        description=(
            "Personal knowledge base: meetings (decisions, action items, transcripts) "
            "and documentation exported from Confluence and Notion."
        ),
        version=version("work-memory"),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.server.cors_origins),
        allow_methods=["GET"],
        allow_headers=["X-API-Key", "Content-Type"],
    )

    protected = [Depends(require_api_key)]

    @app.exception_handler(InvalidDateError)
    @app.exception_handler(UnknownSpaceError)
    def caller_error(request, exc: ValueError) -> JSONResponse:
        # A malformed date or an unknown space is the caller's error, not a
        # server failure. The message says what is accepted.
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get(
        "/api/search", dependencies=protected,
        response_model=list[MeetingHit], response_model_exclude_none=True,
    )
    def search_meetings(
        q: str = Q, top_k: int = TOP_K, date_from: str | None = DATE_FROM, date_to: str | None = DATE_TO
    ):
        """
        Search meetings (hybrid semantic + keyword search, reranked).

        Returns relevant meeting excerpts with decisions, action items,
        and transcript context.
        """
        return get_search().search(MEETINGS, q, top_k=top_k, date_from=date_from, date_to=date_to)

    @app.get(
        "/api/meetings", dependencies=protected,
        response_model=list[MeetingSummary], response_model_exclude_none=True,
    )
    def list_meetings(
        limit: int = Query(20, ge=1, le=500, description="Max meetings to return"),
        date_from: str | None = DATE_FROM,
        date_to: str | None = DATE_TO,
    ):
        """List meetings, most recent first."""
        return get_search().list_entities(MEETINGS, limit=limit, date_from=date_from, date_to=date_to)

    @app.get(
        "/api/meetings/{meeting_id}", dependencies=protected,
        response_model=Meeting, response_model_exclude_none=True,
    )
    def get_meeting(
        meeting_id: str,
        include_transcript: bool = Query(True, description="Include the full transcript"),
    ):
        """
        Get full details for a specific meeting.

        Returns summary, decisions, action items, topics, Granola notes and transcript.
        """
        result = get_search().get_meeting(meeting_id, include_transcript=include_transcript)
        if result is None:
            raise HTTPException(status_code=404, detail="Meeting not found")
        return result

    @app.get(
        "/api/knowledge/search", dependencies=protected,
        response_model=list[MeetingHit | DocumentHit], response_model_exclude_none=True,
    )
    def search_knowledge(
        q: str = Q,
        source: list[SourceName] | None = SOURCE,
        top_k: int = TOP_K,
        date_from: str | None = DATE_FROM,
        date_to: str | None = DATE_TO,
    ):
        """
        Search every source at once: one ranked list, each result names its source.
        """
        specs = [SOURCES[s.value] for s in dict.fromkeys(source)] if source else list(SOURCES.values())
        return get_search().search_sources(specs, q, top_k=top_k, date_from=date_from, date_to=date_to)

    @app.get(
        "/api/documents/{source}/search", dependencies=protected,
        response_model=list[DocumentHit], response_model_exclude_none=True,
    )
    def search_documents(
        source: DocumentSource,
        q: str = Q,
        space: str | None = SPACE,
        top_k: int = TOP_K,
        date_from: str | None = DATE_FROM,
        date_to: str | None = DATE_TO,
    ):
        """Search the pages exported from Confluence or Notion, optionally inside one space."""
        return get_search().search(
            SOURCES[source.value], q, top_k=top_k, date_from=date_from, date_to=date_to, space=space
        )

    @app.get(
        "/api/documents/{source}", dependencies=protected,
        response_model=list[DocumentSummary], response_model_exclude_none=True,
    )
    def list_documents(
        source: DocumentSource,
        space: str | None = SPACE,
        limit: int = Query(20, ge=1, le=500, description="Max pages to return"),
        date_from: str | None = DATE_FROM,
        date_to: str | None = DATE_TO,
    ):
        """List the indexed pages of one source, most recent first."""
        return get_search().list_entities(
            SOURCES[source.value], limit=limit, date_from=date_from, date_to=date_to, space=space
        )

    @app.get(
        "/api/documents/{source}/{doc_id}", dependencies=protected,
        response_model=Document, response_model_exclude_none=True,
    )
    def get_document(source: DocumentSource, doc_id: str):
        """Get one page in full (path, headings, text in chunks)."""
        result = get_search().get_document(SOURCES[source.value], doc_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Document not found")
        return result

    @app.get("/api/health", response_model=Health)
    def health():
        """Check system health (Ollama + Qdrant connectivity)."""
        return get_search().health_check()

    return app
