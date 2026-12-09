"""
What the query service returns, over REST and MCP.

These models are the public contract: the REST API publishes them in its
OpenAPI schema, and the MCP tools return them serialized without their unset
fields. Inside the search engine, candidates stay plain dicts.

A field that is None was not applicable to that result (a transcript excerpt
has no `decisions`); it is left out of the serialized form.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from work_memory.core import CONFLUENCE, MEETINGS, NOTION
from work_memory.core.models import ActionItem


class Result(BaseModel):
    # Points written by an older version may carry keys we no longer serve.
    model_config = ConfigDict(extra="ignore")

    def public(self) -> dict:
        """JSON-ready form, without the fields that do not apply."""
        return self.model_dump(exclude_none=True)


# ── Search hits ───────────────────────────────────────────────────────────────


class Hit(Result):
    source: str  # "meetings" | "confluence" | "notion"
    title: str = ""
    date: str = ""
    chunk_type: str  # "summary" | "raw" | "notes"
    text: str
    retrieval_score: float  # fused rank score (RRF): only comparable within one search
    rerank_score: float | None = None  # P(relevant) from the reranker, when it ran on this hit


class MeetingHit(Hit):
    meeting_id: str
    attendees: list[str] = []
    web_url: str | None = None
    # Summary hits: the structured content of the meeting.
    participants: list[str] | None = None
    people_mentioned: list[str] | None = None
    decisions: list[str] | None = None
    action_items: list[ActionItem] | None = None
    topics: list[str] | None = None
    risks: list[str] | None = None
    open_questions: list[str] | None = None
    key_quotes: list[str] | None = None
    # Transcript and notes hits.
    speakers: list[str] | None = None
    chunk_index: int | None = None


class DocumentHit(Hit):
    doc_id: str
    space: str | None = None  # None: page indexed before spaces were stored
    source_path: str = ""
    parent_path: str | None = None
    headings: list[str] = []
    chunk_index: int | None = None


# ── Listings ──────────────────────────────────────────────────────────────────


class MeetingSummary(Result):
    meeting_id: str
    title: str = ""
    date: str = ""
    attendees: list[str] = []
    participants: list[str] = []
    topics: list[str] = []
    summary: str = ""
    web_url: str | None = None
    # How the meeting was ingested: "granola" | "file" (stored as `source`).
    origin: str | None = Field(default=None, validation_alias="source")


class DocumentSummary(Result):
    doc_id: str
    title: str = ""
    date: str = ""
    space: str | None = None
    source_path: str = ""
    parent_path: str | None = None
    headings: list[str] = []
    summary: str = ""


# ── Full entities ─────────────────────────────────────────────────────────────


class Meeting(Result):
    meeting_id: str
    title: str = ""
    date: str = ""
    web_url: str = ""
    attendees: list[str] = []
    participants: list[str] = []
    people_mentioned: list[str] = []
    summary: str = ""
    decisions: list[str] = []
    action_items: list[ActionItem] = []
    topics: list[str] = []
    risks: list[str] = []
    open_questions: list[str] = []
    key_quotes: list[str] = []
    granola_notes: str = ""
    transcript: str | None = None  # only when asked for
    # Collections indexed by the first version store overlapping chunks only.
    transcript_chunks: list[str] | None = None


class Document(Result):
    doc_id: str
    title: str = ""
    date: str = ""
    space: str | None = None
    source_path: str = ""
    parent_path: str | None = None
    headings: list[str] = []
    summary: str = ""
    content_chunks: list[str] = []


class Health(Result):
    status: str  # "ok" | "degraded"
    ollama: bool
    qdrant: bool


HIT_MODELS: dict[str, type[Hit]] = {
    MEETINGS.key: MeetingHit,
    CONFLUENCE.key: DocumentHit,
    NOTION.key: DocumentHit,
}
SUMMARY_MODELS: dict[str, type[Result]] = {
    MEETINGS.key: MeetingSummary,
    CONFLUENCE.key: DocumentSummary,
    NOTION.key: DocumentSummary,
}
