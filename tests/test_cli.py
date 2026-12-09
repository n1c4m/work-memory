import json

import pytest
from click.testing import CliRunner

from work_memory.core import CONFLUENCE
from work_memory.ingestion import cli as cli_module
from work_memory.ingestion.cli import cli


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("CONFLUENCE_EXPORT_DIR", raising=False)
    monkeypatch.delenv("CONFLUENCE_INGEST_MAX_FILES", raising=False)

    def invoke(*args):
        return CliRunner().invoke(cli, list(args))

    return invoke


@pytest.fixture
def services(monkeypatch, memory_store, fake_embedder):
    """The commands run against the fake embedder and the in-memory Qdrant."""

    def fake_services(spec):
        created = memory_store.ensure_collection(spec, fake_embedder.vector_size())
        return fake_embedder, memory_store, created

    monkeypatch.setattr(cli_module, "_services", fake_services)
    return memory_store


def _export(root, pages):
    root.mkdir(parents=True)
    for name, text in pages.items():
        (root / f"{name}.html").write_text(f"<html><head><title>{name}</title></head><body><p>{text}</p></body></html>")
    return root


def test_a_malformed_environment_stops_every_command(run, monkeypatch):
    monkeypatch.setenv("EMBED_DIMENSIONS", "big")
    result = run("status")
    assert result.exit_code == 1
    assert "EMBED_DIMENSIONS must be an integer" in result.output


def test_status_without_state(run):
    result = run("status")
    assert result.exit_code == 0 and "No sync state yet." in result.output


def test_drop_collections_needs_an_explicit_yes(run):
    result = run("drop-collections", "--only", "notion")
    assert result.exit_code == 2
    assert "Would drop: ['notion']" in result.output


def test_export_folder_is_required(run, services):
    missing = run("ingest-confluence")
    assert missing.exit_code == 2 and "set CONFLUENCE_EXPORT_DIR" in missing.output


def test_export_folder_defaults_to_the_environment(run, services, tmp_path, monkeypatch):
    export = _export(tmp_path / "space", {"a": "alpha", "b": "beta"})
    monkeypatch.setenv("CONFLUENCE_EXPORT_DIR", str(export))
    result = run("ingest-confluence")

    assert result.exit_code == 0, result.output
    assert len(services.list_entities(CONFLUENCE, limit=10)) == 2
    state = json.loads((tmp_path / "data" / ".confluence_sync_state.json").read_text())
    assert state["last_count"] == 2 and len(state["docs"]) == 2


def test_a_capped_run_never_prunes(run, services, tmp_path):
    export = _export(tmp_path / "space", {"a": "alpha", "b": "beta"})
    assert run("ingest-confluence", str(export)).exit_code == 0

    result = run("ingest-confluence", str(export), "--max-files", "1")

    assert result.exit_code == 0, result.output
    assert len(services.list_entities(CONFLUENCE, limit=10)) == 2  # "b" was not listed, not deleted


def test_a_single_page_gets_the_same_id_as_in_its_export(run, services, tmp_path):
    export = _export(tmp_path / "space", {"a": "alpha"})
    assert run("ingest-confluence", str(export)).exit_code == 0

    result = run("ingest-confluence-file", str(export / "a.html"), "--root", str(export))

    assert result.exit_code == 0, result.output
    assert len(services.list_entities(CONFLUENCE, limit=10)) == 1  # replaced, not duplicated
