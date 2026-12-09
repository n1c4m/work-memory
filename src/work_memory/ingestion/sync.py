"""
Granola sync — per-note state, retries and pruning.

Each run lists the *whole* folder (1 request / 30 notes) and diffs every
note's `updated_at` against local state. A note is (re)processed when it is
new, changed, or failed last time. This replaces the old `last_sync`
watermark, which silently skipped notes moved into the folder after a run,
notes edited during a run, and every note whose ingestion had failed.

Notes deleted in Granola or removed from the folder are deleted from Qdrant.

State file (data/.sync_state.json, v2):
  {
    "version": 2,
    "last_run": {started_at, finished_at, listed, processed, ok, failed, ...},
    "notes": {note_id: {title, updated_at, status, error, ingested_at, chunks}}
  }
status ∈ ok | failed | empty | refused | deleted
("refused": the LLM and its fallback declined the content; not retried
until the note changes — use `reingest` to force.)
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

from work_memory.core import MEETINGS
from work_memory.core.embedder import Embedder
from work_memory.core.store import VectorStore
from work_memory.ingestion.extractor import FatalExtractionError, RefusedExtractionError
from work_memory.ingestion.granola import GranolaClient
from work_memory.ingestion.models import MeetingNote
from work_memory.ingestion.pipeline import EmptyContentError, ingest_meeting
from work_memory.ingestion.state import read_json, write_json_atomic

logger = logging.getLogger(__name__)

STATE_VERSION = 2


def _now() -> str:
    return datetime.now(UTC).isoformat()


class SyncState:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict = {"version": STATE_VERSION, "notes": {}}
        if (loaded := read_json(path)) is not None:
            if loaded.get("version") == STATE_VERSION:
                self.data = loaded
            else:
                # v1 only had a `last_sync` watermark: start fresh, every note
                # in the folder will be (re)processed once.
                logger.info("Migrating sync state v1 → v2 (all notes will be re-checked)")
                self.data["migrated_from_v1"] = loaded

    @property
    def notes(self) -> dict:
        return self.data.setdefault("notes", {})

    def save(self) -> None:
        write_json_atomic(self.path, self.data)

    def needs_processing(self, note: dict) -> bool:
        entry = self.notes.get(note["id"])
        if not entry:
            return True
        if entry.get("status") in ("failed", "deleted"):
            return True
        return entry.get("updated_at") != note.get("updated_at")

    def record(self, note_id: str, **fields) -> None:
        entry = self.notes.setdefault(note_id, {})
        entry.update(fields)
        self.save()


def process_note(
    note_id: str,
    client: GranolaClient,
    embedder: Embedder,
    store: VectorStore,
    state: SyncState,
    use_extraction_cache: bool = True,
) -> str:
    """Fetch + ingest one note and record the outcome. Returns the status."""
    title = state.notes.get(note_id, {}).get("title", note_id)
    note: MeetingNote | None = None
    updated_at: str | None = None
    try:
        note = client.get_note(note_id)
        title, updated_at = note.title, note.updated_at
        if note.deleted_at:
            store.delete_entity(MEETINGS, note_id)
            state.record(note_id, title=title, updated_at=updated_at, status="deleted", error=None)
            return "deleted"
        stats = ingest_meeting(note, embedder, store, use_extraction_cache=use_extraction_cache)
        state.record(
            note_id,
            title=title,
            updated_at=updated_at,
            status="ok",
            error=None,
            ingested_at=_now(),
            **stats,
        )
        return "ok"
    except RefusedExtractionError as e:
        logger.error("Extraction refused for '%s' (%s): %s", title, note_id, e)
        state.record(
            note_id, title=title, updated_at=updated_at, status="refused",
            error=str(e)[:500], failed_at=_now(),
        )
        return "refused"
    except EmptyContentError as e:
        logger.warning("Skipping '%s': %s", title, e)
        state.record(note_id, title=title, updated_at=updated_at, status="empty", error=str(e))
        return "empty"
    except Exception as e:  # noqa: BLE001 — any failure is recorded and retried next run
        logger.error("Failed to ingest '%s' (%s): %s", title, note_id, e)
        state.record(note_id, title=title, status="failed", error=str(e)[:500], failed_at=_now())
        if isinstance(e, FatalExtractionError):
            raise
        return "failed"


def run_sync(
    client: GranolaClient,
    embedder: Embedder,
    store: VectorStore,
    state: SyncState,
    folder: str | None,
    limit: int | None = None,
    full: bool = False,
    use_extraction_cache: bool = True,
    prune: bool = True,
) -> dict:
    started = _now()
    folder_id = client.resolve_folder(folder)["id"] if folder else None
    listed = client.list_notes(folder_id=folder_id)
    logger.info("Listed %d notes%s", len(listed), f" in folder '{folder}'" if folder else "")

    live = [n for n in listed if not n.get("deleted_at")]
    pending = live if full else [n for n in live if state.needs_processing(n)]
    pending.sort(key=lambda n: n.get("updated_at", ""), reverse=True)
    todo = pending if limit is None else pending[:limit]
    deferred = len(pending) - len(todo)  # held back by --limit, not up to date
    logger.info(
        "%d notes to process (%d up to date%s)",
        len(todo),
        len(live) - len(pending),
        f", {deferred} left for a later run" if deferred else "",
    )

    counts = {"ok": 0, "failed": 0, "empty": 0, "refused": 0, "deleted": 0}
    aborted = None
    for i, note in enumerate(todo, 1):
        logger.info("[%d/%d] %s", i, len(todo), note.get("title") or note["id"])
        try:
            status = process_note(note["id"], client, embedder, store, state, use_extraction_cache)
        except FatalExtractionError as e:
            counts["failed"] += 1
            aborted = str(e)[:500]
            logger.error(
                "Aborting sync: %s. Fix the LLM configuration (budget, key, model) "
                "and re-run; %d remaining notes were not attempted.",
                e, len(todo) - i,
            )
            break
        counts[status] = counts.get(status, 0) + 1

    pruned = 0
    if prune and live:
        keep = {n["id"] for n in live}
        # Deleted notes and notes moved out of the folder are absent from `keep`.
        stale = store.entity_ids(MEETINGS, source="granola") - keep
        for note_id in stale:
            store.delete_entity(MEETINGS, note_id)
            entry = state.notes.get(note_id, {})
            state.record(note_id, title=entry.get("title", note_id), status="deleted", error=None)
            pruned += 1
        if pruned:
            logger.info("Pruned %d meetings deleted or moved out of the folder", pruned)
    elif prune:
        logger.warning("Empty listing — skipping prune as a safety measure")

    summary = {
        "started_at": started,
        "finished_at": _now(),
        "folder": folder,
        "listed": len(listed),
        "processed": len(todo),
        "pruned": pruned,
        "aborted": aborted,
        "llm_cost_usd": round(
            sum(
                (state.notes.get(n["id"], {}).get("llm_cost_usd") or 0)
                for n in todo
                if state.notes.get(n["id"], {}).get("ingested_at", "") >= started
            ),
            4,
        ),
        **counts,
    }
    state.data["last_run"] = summary
    state.save()
    logger.info(
        "Sync complete: %d ingested, %d failed, %d refused, %d empty, %d pruned, LLM cost $%s",
        counts["ok"], counts["failed"], counts["refused"], counts["empty"], pruned,
        summary["llm_cost_usd"],
    )
    return summary
