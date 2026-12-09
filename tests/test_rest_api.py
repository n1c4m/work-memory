import pytest
from fastapi.testclient import TestClient

from work_memory.core import MEETINGS, Settings
from work_memory.core.store import date_filter
from work_memory.query.models import (
    Document,
    DocumentHit,
    DocumentSummary,
    Health,
    Meeting,
    MeetingHit,
    MeetingSummary,
)
from work_memory.query.rest_api import create_app
from work_memory.query.search import UnknownSpaceError


class FakeSearch:
    def __init__(self):
        self.asked = []  # keyword arguments of every call

    def search(self, spec, query, **kw):
        if kw.get("space") == "zephyr":
            raise UnknownSpaceError("space 'zephyr' matches no space of notion. Available: none")
        if spec is not MEETINGS:
            self.asked.append(kw)
            return [DocumentHit(source=spec.key, doc_id="d1", chunk_type="raw", text="y", retrieval_score=0.4)]
        date_filter(kw.get("date_from"), kw.get("date_to"))  # as the real search does
        self.asked.append(kw)
        return [
            MeetingHit(source="meetings", meeting_id="m1", title="t", chunk_type="raw", text="x", retrieval_score=0.5)
        ]

    def search_sources(self, specs, query, **kw):
        self.asked.append({"sources": [spec.key for spec in specs], **kw})
        return [
            MeetingHit(source="meetings", meeting_id="m1", chunk_type="summary", text="x", retrieval_score=0.5,
                       decisions=["Ship"]),
            DocumentHit(source="notion", doc_id="d1", chunk_type="raw", text="y", retrieval_score=0.4),
        ]

    def get_document(self, spec, doc_id):
        return Document(doc_id=doc_id, title=spec.key) if doc_id == "d1" else None

    def list_entities(self, spec, **kw):
        date_filter(kw.get("date_from"), kw.get("date_to"))
        self.asked.append(kw)
        if spec is MEETINGS:
            return [MeetingSummary.model_validate({"meeting_id": "m1", "title": "t", "source": "granola"})]
        return [DocumentSummary(doc_id="d1", title=spec.key)]

    def get_meeting(self, meeting_id, include_transcript=True):
        return None if meeting_id == "missing" else Meeting(meeting_id=meeting_id)

    def health_check(self):
        return Health(status="ok", ollama=True, qdrant=True)


@pytest.fixture
def search():
    return FakeSearch()


@pytest.fixture
def client_factory(monkeypatch, search):
    def make(api_key):
        if api_key:
            monkeypatch.setenv("REST_API_KEY", api_key)
        else:
            monkeypatch.delenv("REST_API_KEY", raising=False)
        return TestClient(create_app(Settings.from_env(), search))

    return make


def test_api_key_required_when_configured(client_factory, search):
    client = client_factory("s3cret")
    assert client.get("/api/meetings").status_code == 401
    assert client.get("/api/meetings", headers={"X-API-Key": "nope"}).status_code == 401
    ok = client.get("/api/meetings?date_from=2026-10-01", headers={"X-API-Key": "s3cret"})
    assert ok.status_code == 200 and search.asked[-1]["date_from"] == "2026-10-01"
    health = client.get("/api/health")  # health stays open
    assert health.status_code == 200 and health.json() == {"status": "ok", "ollama": True, "qdrant": True}


def test_open_without_key_and_404(client_factory, search):
    client = client_factory(None)
    hits = client.get("/api/search?q=x&top_k=10")
    assert search.asked[-1]["top_k"] == 10
    # Fields that do not apply to this hit (decisions, rerank_score...) are left out.
    assert hits.json() == [
        {"source": "meetings", "meeting_id": "m1", "title": "t", "date": "", "chunk_type": "raw",
         "text": "x", "retrieval_score": 0.5, "attendees": []}
    ]
    assert client.get("/api/search?q=x&top_k=500").status_code == 422
    assert client.get("/api/meetings/missing").status_code == 404
    assert "transcript" not in client.get("/api/meetings/m1").json()


def test_openapi_schema_describes_the_results(client_factory):
    schema = client_factory(None).get("/openapi.json").json()
    hit = schema["components"]["schemas"]["MeetingHit"]["properties"]
    assert {"meeting_id", "text", "decisions", "action_items", "rerank_score"} <= set(hit)


def test_invalid_date_is_a_client_error(client_factory):
    client = client_factory(None)
    for url in ("/api/meetings?date_from=last%20week", "/api/search?q=x&date_to=13/10/2026"):
        response = client.get(url)
        assert response.status_code == 422
        assert "must be an ISO date" in response.json()["detail"]


def test_knowledge_search_mixes_sources(client_factory, search):
    client = client_factory(None)
    hits = client.get("/api/knowledge/search?q=ship").json()
    assert search.asked[-1]["sources"] == ["meetings", "confluence", "notion"]
    assert [(h["source"], h.get("meeting_id"), h.get("doc_id")) for h in hits] == [
        ("meetings", "m1", None), ("notion", None, "d1"),
    ]
    assert hits[0]["decisions"] == ["Ship"] and "decisions" not in hits[1]

    client.get("/api/knowledge/search?q=ship&source=notion&source=meetings")
    assert search.asked[-1]["sources"] == ["notion", "meetings"]
    assert client.get("/api/knowledge/search?q=ship&source=wiki").status_code == 422


def test_documents_are_served_per_source(client_factory, search):
    client = client_factory(None)
    assert client.get("/api/documents/notion/search?q=x&space=atlas").json()[0]["source"] == "notion"
    assert search.asked[-1]["space"] == "atlas"
    unknown = client.get("/api/documents/notion/search?q=x&space=zephyr")
    assert unknown.status_code == 422 and "Available" in unknown.json()["detail"]
    assert client.get("/api/documents/confluence").json() == [
        {"doc_id": "d1", "title": "confluence", "date": "", "source_path": "", "headings": [], "summary": ""}
    ]
    assert client.get("/api/documents/confluence/d1").json()["title"] == "confluence"
    assert client.get("/api/documents/confluence/missing").status_code == 404
    assert client.get("/api/documents/meetings").status_code == 422  # meetings have their own endpoints


def test_listed_meetings_say_how_they_were_ingested(client_factory):
    assert client_factory(None).get("/api/meetings").json()[0]["origin"] == "granola"


def test_document_endpoints_are_protected_too(client_factory):
    client = client_factory("s3cret")
    for url in ("/api/knowledge/search?q=x", "/api/documents/notion", "/api/documents/notion/d1"):
        assert client.get(url).status_code == 401
