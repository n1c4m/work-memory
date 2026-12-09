"""
Export sync — incremental ingestion of a Confluence / Notion HTML export.

State file (one per source, e.g. data/.confluence_sync_state.json):
  {"docs": {doc_id: {title, source_path, content_hash, updated_at, export_root}},
   "last_count": ..., "last_ingested": ..., ...}

- Unchanged pages (same content hash) are skipped.
- Pages that disappeared from the export are pruned. Pruning is scoped to
  the export folder being ingested (`export_root`): a source can be fed from
  several folders, and ingesting one must never delete the pages of another.
  Entries written before `export_root` existed are adopted by the first run
  that sees them again and are otherwise left alone.
- A failed page is not recorded, so the next run retries it.

"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from work_memory.core import SourceSpec
from work_memory.core.embedder import Embedder
from work_memory.core.store import VectorStore
from work_memory.ingestion.models import Page
from work_memory.ingestion.pipeline import EmptyContentError, ingest_document
from work_memory.ingestion.state import read_json, write_json_atomic

logger = logging.getLogger(__name__)

SAVE_EVERY = 25


def content_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def ingest_export(
    spec: SourceSpec,
    pages: list[Page],
    embedder: Embedder,
    store: VectorStore,
    state_path: Path,
    *,
    root: str,
    force: bool = False,
    prune: bool = True,
) -> dict:
    """Ingest the pages of one export folder. Returns the run counters.

    `root` identifies the export folder (its resolved path). Pass
    `prune=False` on a partial listing: unseen pages are not necessarily
    deleted ones.
    """
    state = read_json(state_path) or {}
    state_docs = state.setdefault("docs", {})

    ingested = skipped = empty = failed = 0
    for i, page in enumerate(pages, 1):
        digest = content_hash(page.content)
        known = state_docs.get(page.id)
        if not force and known and known.get("content_hash") == digest:
            known["export_root"] = root
            skipped += 1
            continue
        logger.info("[%d/%d] %s", i, len(pages), page.title)
        try:
            ingest_document(spec, page, embedder, store)
            ingested += 1
        except EmptyContentError as e:
            logger.warning(str(e))
            empty += 1
        except Exception as e:  # noqa: BLE001 — not recorded, so retried next run
            logger.error("Failed to ingest %s '%s': %s", spec.label, page.title, e)
            failed += 1
            continue
        state_docs[page.id] = {
            "title": page.title,
            "source_path": page.source_path,
            "content_hash": digest,
            "updated_at": page.updated_at,
            "export_root": root,
        }
        if i % SAVE_EVERY == 0:
            write_json_atomic(state_path, state)

    pruned = 0
    # An empty listing is more likely a wrong path than a wiped export.
    if prune and pages:
        seen = {page.id for page in pages}
        stale = [
            doc_id
            for doc_id, entry in state_docs.items()
            if entry.get("export_root") == root and doc_id not in seen
        ]
        for doc_id in stale:
            store.delete_entity(spec, doc_id)
            del state_docs[doc_id]
            pruned += 1

    summary = {
        "count": len(pages), "ingested": ingested, "skipped": skipped,
        "empty": empty, "failed": failed, "pruned": pruned,
    }
    state.update(
        last_count=len(pages), last_ingested=ingested, last_skipped=skipped,
        last_failed=failed, last_pruned=pruned,
    )
    write_json_atomic(state_path, state)
    logger.info(
        "%s ingest complete: %d ingested, %d unchanged, %d empty, %d failed, "
        "%d pruned, %d total",
        spec.key, ingested, skipped, empty, failed, pruned, len(pages),
    )
    return summary
