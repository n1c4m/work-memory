"""
Source specifications — one per Qdrant collection.

A "source" is a kind of indexed entity (a meeting, a Confluence page, a
Notion page). Every entity is stored as one `summary` point plus N content
points sharing the same id field, so the store code is fully generic.
"""

from __future__ import annotations

from dataclasses import dataclass

from work_memory.core.config import Settings


@dataclass(frozen=True)
class SourceSpec:
    key: str  # "meetings" | "confluence" | "notion"
    id_field: str  # payload key holding the entity id
    label: str  # human label used in logs / context headers
    # Payload keys returned by list_*  (summary point only).
    list_fields: tuple[str, ...]
    # Extra summary-point payload keys surfaced in search hits.
    summary_hit_fields: tuple[str, ...]
    # Extra content-point payload keys surfaced in search hits.
    content_hit_fields: tuple[str, ...]

    def collection(self, settings: Settings) -> str:
        return {
            "meetings": settings.meetings_collection,
            "confluence": settings.confluence_collection,
            "notion": settings.notion_collection,
        }[self.key]


MEETINGS = SourceSpec(
    key="meetings",
    id_field="meeting_id",
    label="Meeting",
    list_fields=(
        "meeting_id", "title", "date", "attendees", "participants", "topics",
        "summary", "web_url", "source",
    ),
    summary_hit_fields=(
        "participants", "people_mentioned", "decisions", "action_items", "topics",
        "risks", "open_questions", "key_quotes", "web_url",
    ),
    content_hit_fields=("speakers", "chunk_index", "web_url"),
)

CONFLUENCE = SourceSpec(
    key="confluence",
    id_field="doc_id",
    label="Confluence page",
    list_fields=("doc_id", "title", "date", "space", "source_path", "headings", "summary"),
    summary_hit_fields=("space", "source_path", "headings"),
    content_hit_fields=("space", "source_path", "headings", "chunk_index"),
)

NOTION = SourceSpec(
    key="notion",
    id_field="doc_id",
    label="Notion page",
    list_fields=(
        "doc_id", "title", "date", "space", "source_path", "parent_path", "headings", "summary",
    ),
    summary_hit_fields=("space", "source_path", "parent_path", "headings"),
    content_hit_fields=("space", "source_path", "parent_path", "headings", "chunk_index"),
)

SOURCES = {s.key: s for s in (MEETINGS, CONFLUENCE, NOTION)}
