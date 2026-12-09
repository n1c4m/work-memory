import json

import pytest

from work_memory.ingestion import sync
from work_memory.ingestion.extractor import FatalExtractionError, RefusedExtractionError
from work_memory.ingestion.models import MeetingNote
from work_memory.ingestion.sync import SyncState, run_sync

# What the fake pipeline does with each note: {note_id: {"fail", ...}}.
BEHAVIOUR: dict[str, set[str]] = {}


class FakeClient:
    def __init__(self, notes):
        self.notes = {n["id"]: n for n in notes}
        self.fetched = []

    def resolve_folder(self, name):
        return {"id": "fol_1"}

    def list_notes(self, folder_id=None):
        return [
            {k: n[k] for k in ("id", "title", "updated_at")} | {"deleted_at": n.get("deleted_at")}
            for n in self.notes.values()
        ]

    def get_note(self, note_id):
        self.fetched.append(note_id)
        n = self.notes[note_id]
        BEHAVIOUR[note_id] = {k for k in ("refused", "fatal", "fail") if n.get(k)}
        return MeetingNote(
            id=n["id"], title=n["title"], date=n["updated_at"], updated_at=n["updated_at"],
            deleted_at=n.get("deleted_at"), transcript="Me: hi",
        )


class FakeStore:
    def __init__(self, ids=()):
        self.ids = set(ids)
        self.deleted = []

    def entity_ids(self, spec, source=None):
        return set(self.ids)

    def delete_entity(self, spec, entity_id):
        self.deleted.append(entity_id)
        self.ids.discard(entity_id)


@pytest.fixture
def ingested(monkeypatch):
    calls = []

    def fake_ingest(note, embedder, store, use_extraction_cache=True):
        behaviour = BEHAVIOUR.get(note.id, set())
        if "refused" in behaviour:
            raise RefusedExtractionError("declined")
        if "fatal" in behaviour:
            raise FatalExtractionError("over budget")
        if "fail" in behaviour:
            raise RuntimeError("LLM down")
        calls.append(note.id)
        store.ids.add(note.id)
        return {"chunks": 1, "notes_chunks": 0, "llm_cost_usd": 0.05, "extraction_model": "m"}

    monkeypatch.setattr(sync, "ingest_meeting", fake_ingest)
    return calls


def note(i, updated="2026-10-01T00:00:00Z", **kw):
    return {"id": f"not_{i}", "title": f"Meeting {i}", "updated_at": updated, **kw}


def test_only_new_or_changed_notes_are_processed(tmp_path, ingested):
    state = SyncState(tmp_path / "s.json")
    client, store = FakeClient([note(1), note(2)]), FakeStore()
    run_sync(client, None, store, state, folder="Work")
    assert sorted(ingested) == ["not_1", "not_2"]

    ingested.clear()
    client.notes["not_2"]["updated_at"] = "2026-10-02T00:00:00Z"  # e.g. moved into folder
    client.notes["not_3"] = note(3)
    summary = run_sync(client, None, store, SyncState(tmp_path / "s.json"), folder="Work")
    assert sorted(ingested) == ["not_2", "not_3"]
    assert summary["ok"] == 2 and summary["processed"] == 2


def test_failures_are_recorded_and_retried(tmp_path, ingested):
    state = SyncState(tmp_path / "s.json")
    client, store = FakeClient([note(1, fail=True)]), FakeStore()
    summary = run_sync(client, None, store, state, folder=None)
    assert summary["failed"] == 1
    saved = json.loads((tmp_path / "s.json").read_text())
    assert saved["notes"]["not_1"]["status"] == "failed"
    assert "LLM down" in saved["notes"]["not_1"]["error"]

    client.notes["not_1"].pop("fail")
    summary = run_sync(client, None, store, SyncState(tmp_path / "s.json"), folder=None)
    assert summary["ok"] == 1 and ingested == ["not_1"]


def test_prune_removes_notes_gone_from_folder(tmp_path, ingested):
    store = FakeStore(ids={"not_1", "not_old"})
    client = FakeClient([note(1), note(2, deleted_at="2026-10-05T00:00:00Z")])
    summary = run_sync(client, None, store, SyncState(tmp_path / "s.json"), folder="Work")
    assert store.deleted == ["not_old"]
    assert summary["pruned"] == 1
    assert "not_2" not in ingested


def test_empty_listing_never_prunes(tmp_path, ingested):
    store = FakeStore(ids={"not_1"})
    run_sync(FakeClient([]), None, store, SyncState(tmp_path / "s.json"), folder="Work")
    assert store.deleted == []


def test_limit_processes_most_recent_first(tmp_path, ingested, caplog):
    client = FakeClient([note(1, "2026-10-01T00:00:00Z"), note(2, "2026-10-03T00:00:00Z")])
    with caplog.at_level("INFO"):
        run_sync(client, None, FakeStore(), SyncState(tmp_path / "s.json"), folder=None, limit=1)
    assert ingested == ["not_2"]
    # The note held back by the limit is not reported as up to date.
    assert "1 notes to process (0 up to date, 1 left for a later run)" in caplog.text


def test_v1_state_is_migrated(tmp_path, ingested):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"last_sync": "2026-10-14T14:45:57", "last_count": 0}))
    state = SyncState(path)
    run_sync(FakeClient([note(1)]), None, FakeStore(), state, folder=None)
    saved = json.loads(path.read_text())
    assert saved["version"] == 2 and saved["migrated_from_v1"]["last_sync"]
    assert ingested == ["not_1"]


def test_fatal_error_aborts_the_run(tmp_path, ingested):
    client = FakeClient([
        note(1, "2026-10-03T00:00:00Z", fatal=True),
        note(2, "2026-10-02T00:00:00Z"),
        note(3, "2026-10-01T00:00:00Z"),
    ])
    summary = run_sync(client, None, FakeStore(), SyncState(tmp_path / "s.json"), folder=None)
    assert summary["aborted"] and summary["failed"] == 1
    assert ingested == [] and client.fetched == ["not_1"]
    saved = json.loads((tmp_path / "s.json").read_text())
    assert saved["notes"]["not_1"]["status"] == "failed"
    assert "not_2" not in saved["notes"]  # untouched, picked up next run


def test_refused_note_is_not_retried_until_it_changes(tmp_path, ingested):
    client = FakeClient([note(1, refused=True)])
    summary = run_sync(client, None, FakeStore(), SyncState(tmp_path / "s.json"), folder=None)
    assert summary["refused"] == 1 and not summary["aborted"]
    summary = run_sync(client, None, FakeStore(), SyncState(tmp_path / "s.json"), folder=None)
    assert summary["processed"] == 0
    client.notes["not_1"]["updated_at"] = "2026-10-09T00:00:00Z"
    client.notes["not_1"].pop("refused")
    summary = run_sync(client, None, FakeStore(), SyncState(tmp_path / "s.json"), folder=None)
    assert summary["ok"] == 1


def test_run_cost_is_summed(tmp_path, ingested):
    summary = run_sync(FakeClient([note(1), note(2)]), None, FakeStore(), SyncState(tmp_path / "s.json"), folder=None)
    assert summary["llm_cost_usd"] == 0.1
