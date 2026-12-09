import json

from work_memory.core import CONFLUENCE
from work_memory.ingestion.export_sync import ingest_export
from work_memory.ingestion.html_export import CONFLUENCE_EXPORT, load_export

PAGE = "<html><head><title>{title}</title></head><body><p>{body}</p></body></html>"


def _export(root, pages):
    root.mkdir(exist_ok=True)
    for name, body in pages.items():
        (root / f"{name}.html").write_text(PAGE.format(title=name, body=body))
    return root


def _ingest(root, memory_store, fake_embedder, state_path, **kw):
    pages = load_export(root, CONFLUENCE_EXPORT)
    return ingest_export(
        CONFLUENCE, pages, fake_embedder, memory_store, state_path, root=str(root.resolve()), **kw
    )


def _titles(memory_store):
    return {d["title"] for d in memory_store.list_entities(CONFLUENCE, limit=100)}


def test_ingesting_a_second_folder_keeps_the_first(tmp_path, memory_store, fake_embedder):
    memory_store.ensure_collection(CONFLUENCE, 8)
    state = tmp_path / "state.json"
    space_a = _export(tmp_path / "space_a", {"runbook": "restart the service"})
    space_b = _export(tmp_path / "space_b", {"adr": "we chose events"})

    _ingest(space_a, memory_store, fake_embedder, state)
    summary = _ingest(space_b, memory_store, fake_embedder, state)

    assert summary["pruned"] == 0
    assert _titles(memory_store) == {"runbook", "adr"}


def test_page_removed_from_its_folder_is_pruned(tmp_path, memory_store, fake_embedder):
    memory_store.ensure_collection(CONFLUENCE, 8)
    state = tmp_path / "state.json"
    space_a = _export(tmp_path / "space_a", {"runbook": "restart the service", "old": "obsolete"})
    space_b = _export(tmp_path / "space_b", {"adr": "we chose events"})
    _ingest(space_a, memory_store, fake_embedder, state)
    _ingest(space_b, memory_store, fake_embedder, state)

    (space_a / "old.html").unlink()
    summary = _ingest(space_a, memory_store, fake_embedder, state)

    assert summary == {"count": 1, "ingested": 0, "skipped": 1, "empty": 0, "failed": 0, "pruned": 1}
    assert _titles(memory_store) == {"runbook", "adr"}
    assert len(json.loads(state.read_text())["docs"]) == 2


def test_no_prune_on_a_partial_or_empty_listing(tmp_path, memory_store, fake_embedder):
    memory_store.ensure_collection(CONFLUENCE, 8)
    state = tmp_path / "state.json"
    space = _export(tmp_path / "space", {"a": "alpha", "b": "beta"})
    _ingest(space, memory_store, fake_embedder, state)
    root = str(space.resolve())

    partial = load_export(space, CONFLUENCE_EXPORT, max_files=1)
    ingest_export(CONFLUENCE, partial, fake_embedder, memory_store, state, root=root, prune=False)
    ingest_export(CONFLUENCE, [], fake_embedder, memory_store, state, root=root)

    assert _titles(memory_store) == {"a", "b"}


def test_entry_without_export_root_is_adopted_when_seen_and_kept_otherwise(
    tmp_path, memory_store, fake_embedder
):
    memory_store.ensure_collection(CONFLUENCE, 8)
    state = tmp_path / "state.json"
    space = _export(tmp_path / "space", {"a": "alpha", "b": "beta"})
    _ingest(space, memory_store, fake_embedder, state)
    # State written before pruning was scoped: no export_root on any entry.
    legacy = json.loads(state.read_text())
    for entry in legacy["docs"].values():
        del entry["export_root"]
    state.write_text(json.dumps(legacy))

    (space / "b.html").unlink()
    summary = _ingest(space, memory_store, fake_embedder, state)

    assert summary["pruned"] == 0  # "b" cannot be attributed to this folder
    roots = {e["title"]: e.get("export_root") for e in json.loads(state.read_text())["docs"].values()}
    assert roots == {"a": str(space.resolve()), "b": None}


def test_same_file_name_in_two_exports_is_two_documents(tmp_path, memory_store, fake_embedder):
    memory_store.ensure_collection(CONFLUENCE, 8)
    state = tmp_path / "state.json"
    # Every Confluence space export has an index.html at its root.
    space_a = _export(tmp_path / "space_a", {"index": "home of team A"})
    space_b = _export(tmp_path / "space_b", {"index": "home of team B"})

    _ingest(space_a, memory_store, fake_embedder, state)
    _ingest(space_b, memory_store, fake_embedder, state)
    _ingest(space_a, memory_store, fake_embedder, state)  # unchanged: nothing to redo

    assert len(memory_store.list_entities(CONFLUENCE, limit=100)) == 2
    assert len(json.loads(state.read_text())["docs"]) == 2
