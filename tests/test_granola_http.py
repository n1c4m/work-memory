import httpx
import pytest

from work_memory.ingestion import granola
from work_memory.ingestion.granola import GranolaClient


@pytest.fixture
def api(monkeypatch):
    """Route the client's HTTP calls to a handler; no real sleep."""
    requests = []
    real_client = httpx.Client

    def install(handler):
        def recording(request):
            requests.append(request)
            return handler(request)

        monkeypatch.setattr(
            granola.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(recording), **kw)
        )
        return requests

    monkeypatch.setattr(granola.time, "sleep", lambda s: None)
    return install


def test_listing_follows_the_cursor(api):
    pages = {
        None: {"notes": [{"id": "not_1"}], "hasMore": True, "cursor": "c2"},
        "c2": {"notes": [{"id": "not_2"}], "hasMore": False},
    }
    requests = api(lambda r: httpx.Response(200, json=pages[r.url.params.get("cursor")]))

    notes = GranolaClient(api_key="grn_test").list_notes(folder_id="fol_1")

    assert [n["id"] for n in notes] == ["not_1", "not_2"]
    assert all(r.url.params["folder_id"] == "fol_1" for r in requests)
    assert requests[0].headers["Authorization"] == "Bearer grn_test"


def test_rate_limit_is_retried(api):
    answers = iter([httpx.Response(429, headers={"Retry-After": "1"}), httpx.Response(200, json={"folders": []})])
    requests = api(lambda r: next(answers))
    assert GranolaClient(api_key="grn_test").get_folders() == []
    assert len(requests) == 2


def test_a_rejected_key_says_so(api):
    api(lambda r: httpx.Response(401))
    client = GranolaClient(api_key="grn_test")
    with pytest.raises(RuntimeError, match="401 Unauthorized. Check GRANOLA_API_KEY"):
        client.list_notes()
    assert client.health_check() is False


def test_an_unknown_folder_aborts_instead_of_listing_everything(api):
    api(lambda r: httpx.Response(200, json={"folders": [{"id": "fol_1", "name": "Work"}]}))
    client = GranolaClient(api_key="grn_test")
    assert client.resolve_folder("work")["id"] == "fol_1"  # case-insensitive
    with pytest.raises(RuntimeError, match="could not be resolved"):
        client.resolve_folder("Wrok")


def test_get_note_asks_for_the_transcript(api):
    requests = api(lambda r: httpx.Response(200, json={"id": "not_1", "title": "T", "updated_at": "u"}))
    note = GranolaClient(api_key="grn_test").get_note("not_1")
    assert (note.id, note.title, note.transcript) == ("not_1", "T", "")
    assert requests[0].url.path == "/v1/notes/not_1" and requests[0].url.params["include"] == "transcript"


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.delenv("GRANOLA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GRANOLA_API_KEY is not set"):
        GranolaClient()
