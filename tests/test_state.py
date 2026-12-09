import json

import pytest

from work_memory.ingestion import state
from work_memory.ingestion.state import read_json, write_json_atomic


def test_round_trip_and_missing_file(tmp_path):
    path = tmp_path / "nested" / "state.json"
    assert read_json(path) is None
    write_json_atomic(path, {"notes": {"a": "é"}})
    assert read_json(path) == {"notes": {"a": "é"}}


def test_an_interrupted_write_keeps_the_previous_state(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    write_json_atomic(path, {"version": 1})

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(state.json, "dump", killed)
    with pytest.raises(KeyboardInterrupt):
        write_json_atomic(path, {"version": 2})

    assert json.loads(path.read_text()) == {"version": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]  # no temp file left behind
