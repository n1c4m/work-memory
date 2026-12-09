"""
Ingestion pipeline — turn a meeting or a page into Qdrant points.

Meetings:  1 summary point (LLM extraction + full transcript & notes in the
           payload) + transcript chunks (chunk_type="raw") + Granola notes
           chunks (chunk_type="notes").
Pages:     1 summary point (title / path / headings) + content chunks.

Every chunk is embedded with a short context header (title, date,
attendees or path) so that "the meeting with Lucie" or a page title
matches chunks that never mention it. The stored `text` stays the raw chunk.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from work_memory.core import MEETINGS, SourceSpec
from work_memory.core.embedder import Embedder
from work_memory.core.sparse import encode_document
from work_memory.core.store import PointData, VectorStore
from work_memory.ingestion.chunker import chunk_text, chunk_transcript
from work_memory.ingestion.extractor import extract_structure
from work_memory.ingestion.models import Extraction, MeetingNote, Page

logger = logging.getLogger(__name__)

# (point key, text to embed, payload)
Item = tuple[str, str, dict]


class EmptyContentError(ValueError):
    """The entity has nothing to index (no transcript, no notes, no text)."""


def _now() -> str:
    return datetime.now(UTC).isoformat()


def build_summary_text(note: MeetingNote, extraction: Extraction) -> str:
    """Rich text embedded for the meeting summary point."""
    parts = [f"Meeting: {note.title}"]
    if note.date:
        parts.append(f"Date: {note.date[:10]}")
    if note.attendees:
        parts.append(f"Attendees: {', '.join(note.attendees)}")
    if extraction.participants:
        parts.append("Participants: " + ", ".join(extraction.participants))
    if extraction.people_mentioned:
        parts.append("People mentioned: " + ", ".join(extraction.people_mentioned))
    if extraction.summary:
        parts.append(f"Summary: {extraction.summary}")
    if extraction.decisions:
        parts.append("Decisions: " + "; ".join(extraction.decisions))
    if extraction.action_items:
        actions = [f"{a.owner}: {a.task}" for a in extraction.action_items]
        parts.append("Action items: " + "; ".join(actions))
    if extraction.topics:
        parts.append("Topics: " + ", ".join(extraction.topics))
    if extraction.risks:
        parts.append("Risks: " + "; ".join(extraction.risks))
    if extraction.open_questions:
        parts.append("Open questions: " + "; ".join(extraction.open_questions))
    if extraction.key_quotes:
        parts.append("Key quotes: " + " | ".join(extraction.key_quotes[:3]))
    return "\n".join(parts)


def meeting_context_header(title: str, date: str, attendees: list[str]) -> str:
    header = f"Meeting: {title}"
    if date:
        header += f" ({date[:10]})"
    if attendees:
        header += "\nAttendees: " + ", ".join(attendees[:8])
    return header


def _embed_points(embedder: Embedder, items: list[Item]) -> list[PointData]:
    vectors = embedder.embed_documents([text for _, text, _ in items])
    return [
        PointData(key=key, dense=vec, sparse=encode_document(text), payload=payload)
        for (key, text, payload), vec in zip(items, vectors, strict=True)
    ]


def ingest_meeting(
    note: MeetingNote,
    embedder: Embedder,
    store: VectorStore,
    source: str = "granola",
    use_extraction_cache: bool = True,
) -> dict:
    """Index one meeting. Raises on any failure (caller records it)."""
    transcript, notes = note.transcript, note.notes
    if not transcript.strip() and not notes.strip():
        raise EmptyContentError(f"'{note.title}' has no transcript and no notes")

    logger.info("Ingesting meeting: '%s' (%s)", note.title, note.id)
    extraction, meta = extract_structure(
        transcript=transcript or notes,
        title=note.title,
        attendees=note.attendees,
        notes=notes if transcript.strip() else "",
        meeting_id=note.id,
        use_cache=use_extraction_cache,
        date=note.date,
        owner=note.owner,
    )

    base = {
        "source": source,
        "title": note.title,
        "date": note.date,
        "attendees": note.attendees,
        "web_url": note.web_url,
    }
    summary_text = build_summary_text(note, extraction)
    items: list[Item] = [
        (
            "summary",
            summary_text,
            {
                **base,
                "chunk_type": "summary",
                "text": summary_text,
                **extraction.model_dump(),
                "notes": notes,
                "transcript": transcript,
                "updated_at": note.updated_at,
                "ingested_at": _now(),
                "extraction_model": meta.model,
            },
        )
    ]

    header = meeting_context_header(note.title, note.date, note.attendees)
    raw_chunks = chunk_transcript(transcript)
    for c in raw_chunks:
        items.append(
            (
                f"raw:{c.index}",
                f"{header}\n\n{c.text}",
                {**base, "chunk_type": "raw", "chunk_index": c.index, "speakers": c.speakers, "text": c.text},
            )
        )
    notes_chunks = chunk_text(notes)
    for c in notes_chunks:
        items.append(
            (
                f"notes:{c.index}",
                f"{header}\nGranola notes\n\n{c.text}",
                {**base, "chunk_type": "notes", "chunk_index": c.index, "text": c.text},
            )
        )

    logger.info("  → Embedding %d texts...", len(items))
    store.replace_entity(MEETINGS, note.id, _embed_points(embedder, items))
    logger.info(
        "  ✓ '%s': 1 summary + %d transcript + %d notes chunks",
        note.title, len(raw_chunks), len(notes_chunks),
    )
    return {
        "chunks": len(raw_chunks),
        "notes_chunks": len(notes_chunks),
        "extraction_model": meta.model,
        "llm_cost_usd": meta.cost_usd,
    }


def ingest_document(spec: SourceSpec, page: Page, embedder: Embedder, store: VectorStore) -> dict:
    """Index one Confluence / Notion page. Raises EmptyContentError if empty."""
    chunks = chunk_text(page.content)
    if not chunks:
        raise EmptyContentError(f"{spec.label} '{page.title}' is empty")

    summary_parts = [f"Document: {page.title}", f"Space: {page.space}", f"Source path: {page.source_path}"]
    if page.parent_path:
        summary_parts.append(f"Parent path: {page.parent_path}")
    if page.headings:
        summary_parts.append("Headings: " + ", ".join(page.headings[:15]))
    summary_text = "\n".join(summary_parts)

    base = {
        "source": spec.key,
        "title": page.title,
        "date": page.updated_at,
        "space": page.space,
        "source_path": page.source_path,
        "parent_path": page.parent_path,
        "headings": page.headings,
    }
    location = page.parent_path or page.source_path
    # The space is embedded with every chunk: "the Atlas release process"
    # matches a page that never names its own project.
    header = f"{spec.label}: {page.title}\nSpace: {page.space}\nLocation: {location}"
    items: list[Item] = [("summary", summary_text, {**base, "chunk_type": "summary", "text": summary_text})]
    for c in chunks:
        items.append(
            (
                f"raw:{c.index}",
                f"{header}\n\n{c.text}",
                {**base, "chunk_type": "raw", "chunk_index": c.index, "text": c.text},
            )
        )

    store.replace_entity(spec, page.id, _embed_points(embedder, items))
    logger.info("  ✓ %s '%s': %d chunks", spec.label, page.title, len(chunks))
    return {"chunks": len(chunks)}
