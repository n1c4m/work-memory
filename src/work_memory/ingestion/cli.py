"""
Ingestion CLI (`work-memory-ingest`).

Commands:
  sync                    Sync the Granola folder (new / changed / failed notes)
  reingest NOTE_ID        Force re-ingestion of one Granola note
  status                  Show sync state (last run, failed notes)
  ingest-file PATH        Ingest a local transcript file (.txt, .md, .json)
  ingest-confluence [DIR] Ingest a Confluence HTML export folder
  ingest-confluence-file  Ingest one Confluence HTML file
  ingest-notion [DIR]     Ingest a Notion HTML export folder
  ingest-notion-file      Ingest one Notion HTML file
  drop-collections        Delete Qdrant collections (+ matching sync state)
  health                  Check Ollama, Qdrant and the Granola API
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import click

from work_memory.core import CONFLUENCE, MEETINGS, NOTION, SOURCES, SourceSpec, get_settings
from work_memory.core.config import ConfigError
from work_memory.core.embedder import Embedder
from work_memory.core.store import VectorStore
from work_memory.ingestion.export_sync import ingest_export
from work_memory.ingestion.extractor import FatalExtractionError
from work_memory.ingestion.granola import GranolaClient, load_transcript_file
from work_memory.ingestion.html_export import (
    CONFLUENCE_EXPORT,
    NOTION_EXPORT,
    ExportFormat,
    load_export,
    load_page,
)
from work_memory.ingestion.pipeline import ingest_document, ingest_meeting
from work_memory.ingestion.sync import SyncState, process_note, run_sync

logger = logging.getLogger(__name__)

STATE_FILES = {
    "meetings": ".sync_state.json",
    "confluence": ".confluence_sync_state.json",
    "notion": ".notion_sync_state.json",
}


def _state_path(key: str) -> Path:
    return get_settings().data_dir / STATE_FILES[key]


def _services(spec: SourceSpec) -> tuple[Embedder, VectorStore, bool]:
    """Embedder + store with the collection ensured. Returns created flag."""
    embedder = Embedder()
    store = VectorStore()
    created = store.ensure_collection(spec, vector_size=embedder.vector_size())
    return embedder, store, created


@click.group()
def cli():
    """Work Memory — ingestion."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # LiteLLM and httpx are very chatty at INFO.
    logging.getLogger("LiteLLM").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        get_settings()  # fail now on a malformed environment, not mid-run
    except ConfigError as e:
        raise click.ClickException(str(e)) from None


# ── Granola ───────────────────────────────────────────────────────────────────


@cli.command()
@click.option("--limit", type=int, default=None, help="Process at most N notes (newest first).")
@click.option("--full", is_flag=True, help="Re-process every note in the folder.")
@click.option("--refresh-extraction", is_flag=True, help="Ignore the LLM extraction cache.")
@click.option("--no-prune", is_flag=True, help="Keep meetings deleted / moved out of the folder.")
def sync(limit, full, refresh_extraction, no_prune):
    """Sync Granola notes (new, changed or previously failed)."""
    embedder, store, created = _services(MEETINGS)
    state = SyncState(_state_path("meetings"))
    if created:
        logger.info("Meetings collection was just created — running a full sync")
        full = True
    summary = run_sync(
        GranolaClient(),
        embedder,
        store,
        state,
        folder=get_settings().granola.folder or None,
        limit=limit,
        full=full,
        use_extraction_cache=not refresh_extraction,
        prune=not no_prune,
    )
    if summary["aborted"]:
        sys.exit(1)
    if summary["failed"]:
        logger.error("%d notes failed — run `status` for details", summary["failed"])
        sys.exit(1)


@cli.command()
@click.argument("note_id")
@click.option("--refresh-extraction", is_flag=True, help="Ignore the LLM extraction cache.")
def reingest(note_id, refresh_extraction):
    """Force re-ingestion of one Granola note (e.g. not_XXXX)."""
    embedder, store, _ = _services(MEETINGS)
    state = SyncState(_state_path("meetings"))
    try:
        status = process_note(
            note_id, GranolaClient(), embedder, store, state,
            use_extraction_cache=not refresh_extraction,
        )
    except FatalExtractionError:
        status = "failed"
    click.echo(f"{note_id}: {status}")
    sys.exit(0 if status in ("ok", "deleted") else 1)


@cli.command()
def status():
    """Show the Granola sync state."""
    path = _state_path("meetings")
    if not path.exists():
        click.echo("No sync state yet.")
        return
    state = SyncState(path)
    notes = state.notes
    by_status: dict[str, int] = {}
    for entry in notes.values():
        by_status[entry.get("status", "?")] = by_status.get(entry.get("status", "?"), 0) + 1
    click.echo(f"Notes tracked: {len(notes)}  {by_status}")
    total_cost = sum((e.get("llm_cost_usd") or 0) for e in notes.values())
    models = sorted({e.get("extraction_model") for e in notes.values() if e.get("extraction_model")})
    click.echo(f"LLM cost recorded: ${total_cost:.2f}  models: {models}")
    if last := state.data.get("last_run"):
        click.echo("Last run: " + json.dumps(last, ensure_ascii=False))
    for note_id, entry in sorted(notes.items(), key=lambda kv: kv[1].get("title", "")):
        if entry.get("status") in ("failed", "empty", "refused"):
            click.echo(f"  [{entry['status']}] {entry.get('title')} ({note_id}): {entry.get('error')}")


@cli.command("ingest-file")
@click.argument("path", type=click.Path(exists=True))
def ingest_file(path):
    """Ingest a local transcript file (.txt, .md, .json)."""
    embedder, store, _ = _services(MEETINGS)
    ingest_meeting(load_transcript_file(path), embedder, store, source="file")


# ── Confluence / Notion exports ───────────────────────────────────────────────


def _ingest_folder(
    spec: SourceSpec,
    fmt: ExportFormat,
    folder: str | None,
    default_folder: str,
    env_name: str,
    max_files: int | None,
    force: bool,
) -> None:
    folder = folder or default_folder
    if not folder:
        raise click.UsageError(f"Give an export folder, or set {env_name}.")
    if not Path(folder).is_dir():
        raise click.UsageError(f"{fmt.name} export folder not found: {folder}")

    pages = load_export(folder, fmt, max_files=max_files)
    logger.info("Discovered %d %s pages", len(pages), fmt.name)
    embedder, store, created = _services(spec)
    if created:
        logger.info("%s collection was just created — ignoring content-hash state", spec.key)
        force = True
    summary = ingest_export(
        spec, pages, embedder, store, _state_path(spec.key),
        root=str(Path(folder).resolve()),
        force=force,
        # Never prune on a capped run: unseen pages are not necessarily deleted.
        prune=max_files is None,
    )
    if summary["failed"]:
        sys.exit(1)


def _ingest_one_page(spec: SourceSpec, fmt: ExportFormat, path: str, root: str | None) -> None:
    page = load_page(path, root or Path(path).parent, fmt)
    if page is None:
        logger.warning("Skipped %s: generated index page", path)
        return
    embedder, store, _ = _services(spec)
    ingest_document(spec, page, embedder, store)


_folder = click.argument("folder", required=False, type=click.Path(file_okay=False))
_max_files = click.option("--max-files", type=int, default=None, help="Max pages to ingest.")
_force = click.option("--force", is_flag=True, help="Re-ingest unchanged pages too.")
_page = click.argument("path", type=click.Path(exists=True, dir_okay=False))
_root = click.option(
    "--root", type=click.Path(exists=True, file_okay=False), default=None,
    help="Export folder the page belongs to (default: the page's folder). "
    "The page id depends on it: use the folder you ingest with the folder command.",
)


@cli.command("ingest-confluence")
@_folder
@_max_files
@_force
def ingest_confluence(folder, max_files, force):
    """Ingest a Confluence HTML export folder (default: CONFLUENCE_EXPORT_DIR)."""
    exports = get_settings().exports
    _ingest_folder(
        CONFLUENCE, CONFLUENCE_EXPORT, folder, exports.confluence_dir, "CONFLUENCE_EXPORT_DIR",
        max_files if max_files is not None else exports.confluence_max_files, force,
    )


@cli.command("ingest-confluence-file")
@_page
@_root
def ingest_confluence_file(path, root):
    """Ingest a single Confluence HTML file."""
    _ingest_one_page(CONFLUENCE, CONFLUENCE_EXPORT, path, root)


@cli.command("ingest-notion")
@_folder
@_max_files
@_force
def ingest_notion(folder, max_files, force):
    """Ingest a Notion HTML export folder (default: NOTION_EXPORT_DIR)."""
    exports = get_settings().exports
    _ingest_folder(
        NOTION, NOTION_EXPORT, folder, exports.notion_dir, "NOTION_EXPORT_DIR",
        max_files if max_files is not None else exports.notion_max_files, force,
    )


@cli.command("ingest-notion-file")
@_page
@_root
def ingest_notion_file(path, root):
    """Ingest a single Notion HTML file."""
    _ingest_one_page(NOTION, NOTION_EXPORT, path, root)


# ── Maintenance ───────────────────────────────────────────────────────────────


@cli.command("drop-collections")
@click.option("--only", type=click.Choice(sorted(SOURCES)), multiple=True,
              help="Restrict to these sources (default: all).")
@click.option("--yes", is_flag=True, help="Required: confirm the deletion.")
def drop_collections(only, yes):
    """DELETE Qdrant collections and their sync state (irreversible)."""
    keys = list(only) or sorted(SOURCES)
    if not yes:
        click.echo(f"Would drop: {keys}. Re-run with --yes to confirm.")
        sys.exit(2)
    store = VectorStore()
    for key in keys:
        store.drop_collection(SOURCES[key])
        state_path = _state_path(key)
        if state_path.exists():
            backup = state_path.with_suffix(".json.bak")
            state_path.replace(backup)
            click.echo(f"Moved {state_path.name} → {backup.name}")
    click.echo(f"Dropped: {keys}")


@cli.command()
def health():
    """Check connectivity to Ollama, Qdrant, and the Granola API."""
    ollama_ok = Embedder().health_check()
    qdrant_ok = VectorStore().health_check()
    logger.info("Qdrant: %s", "✓" if qdrant_ok else "✗")
    granola_ok = True
    if get_settings().granola.api_key:
        granola_ok = GranolaClient().health_check()
        logger.info("Granola API: %s", "✓" if granola_ok else "✗")
    else:
        logger.warning("GRANOLA_API_KEY not set — Granola sync unavailable")

    if ollama_ok and qdrant_ok and granola_ok:
        logger.info("All systems healthy ✓")
        sys.exit(0)
    logger.error("Health check failed")
    sys.exit(1)


if __name__ == "__main__":
    cli()
