import asyncio

import pytest
from fastmcp import Client
from starlette.testclient import TestClient

from work_memory.core import CONFLUENCE, MEETINGS, NOTION, Settings
from work_memory.core.store import date_filter
from work_memory.query.mcp_server import MCP_PATH, create_server
from work_memory.query.models import Document, DocumentHit, MeetingHit, MeetingSummary
from work_memory.query.search import UnknownSpaceError


class FakeSearch:
    def __init__(self):
        self.searched = []  # the sources of every search
        self.scoped = []  # (source, space) of every per-source call

    def search_sources(self, specs, query, **kw):
        date_filter(kw.get("date_from"), kw.get("date_to"))  # as the real search does
        self.searched.append([spec.key for spec in specs])
        hits = {
            "meetings": MeetingHit(source="meetings", meeting_id="m1", chunk_type="raw", text="x", retrieval_score=0.5),
            "confluence": DocumentHit(source="confluence", doc_id="d1", chunk_type="raw", text="y", retrieval_score=0.4),
            "notion": DocumentHit(source="notion", doc_id="d2", chunk_type="raw", text="z", retrieval_score=0.3),
        }
        return [hits[spec.key] for spec in specs]

    def search(self, spec, query, **kw):
        if kw.get("space") == "zephyr":
            raise UnknownSpaceError("space 'zephyr' matches no space of confluence. Available: 'Atlas_Home' (2 pages)")
        self.scoped.append((spec.key, kw.get("space")))
        return self.search_sources([spec], query, **{k: v for k, v in kw.items() if k != "space"})

    def list_entities(self, spec, **kw):
        date_filter(kw.get("date_from"), kw.get("date_to"))
        self.scoped.append((spec.key, kw.get("space")))
        return [MeetingSummary(meeting_id="m1", title="t")]

    def get_meeting(self, meeting_id, include_transcript=True):
        return None

    def get_document(self, spec, doc_id):
        return Document(doc_id=doc_id, title="Release process") if doc_id == "d1" else None


@pytest.fixture
def search():
    return FakeSearch()


@pytest.fixture
def call(search):
    server = create_server(Settings.from_env(), search)

    def _call(tool, arguments):
        async def run():
            async with Client(server) as client:
                return await client.call_tool(tool, arguments, raise_on_error=False)

        return asyncio.run(run())

    return _call


def test_ten_tools_all_declared_read_only(search):
    async def tools():
        async with Client(create_server(Settings.from_env(), search)) as client:
            return await client.list_tools()

    listed = asyncio.run(tools())
    assert len(listed) == 10
    assert all(t.annotations.readOnlyHint and t.annotations.openWorldHint is False for t in listed)
    assert all(t.description for t in listed)


def test_search_knowledge_covers_every_source_by_default(call, search):
    result = call("search_knowledge", {"query": "release"})
    assert [hit["source"] for hit in result.data] == ["meetings", "confluence", "notion"]
    assert search.searched == [[MEETINGS.key, CONFLUENCE.key, NOTION.key]]


def test_search_knowledge_can_be_restricted(call, search):
    call("search_knowledge", {"query": "release", "sources": ["notion", "notion"]})
    assert search.searched == [["notion"]]
    unknown = call("search_knowledge", {"query": "release", "sources": ["wiki"]})
    assert unknown.is_error is True  # rejected by the tool's schema


def test_each_source_tool_searches_its_own_source_only(call, search):
    call("search_meetings", {"query": "release"})
    call("search_confluence_docs", {"query": "release"})
    call("search_notion_docs", {"query": "release"})
    assert search.searched == [["meetings"], ["confluence"], ["notion"]]


def test_a_named_space_is_passed_on_and_an_unknown_one_can_be_corrected(call, search):
    call("search_confluence_docs", {"query": "release", "space": "atlas"})
    call("list_notion_docs", {"space": "atlas"})
    assert search.scoped == [("confluence", "atlas"), ("notion", "atlas")]

    unknown = call("search_confluence_docs", {"query": "release", "space": "zephyr"})
    assert unknown.is_error is True
    assert "Available: 'Atlas_Home' (2 pages)" in unknown.content[0].text


def test_results_leave_out_the_fields_that_do_not_apply(call):
    result = call("search_meetings", {"query": "roadmap"})
    assert result.is_error is False
    assert result.data == [
        {"source": "meetings", "meeting_id": "m1", "title": "", "date": "", "chunk_type": "raw",
         "text": "x", "retrieval_score": 0.5, "attendees": []}
    ]


def test_documents_accept_date_filters(call):
    assert call("list_confluence_docs", {"date_from": "2026-03-01"}).is_error is False
    assert call("search_notion_docs", {"query": "onboarding", "date_to": "2026-03-01"}).is_error is False


@pytest.mark.parametrize(
    "tool, arguments",
    [
        ("list_meetings", {"date_from": "last week"}),
        ("search_meetings", {"query": "roadmap", "date_to": "last week"}),
        ("search_knowledge", {"query": "roadmap", "date_from": "last week"}),
        ("list_notion_docs", {"date_to": "last week"}),
    ],
)
def test_invalid_date_is_a_tool_error_the_model_can_correct(call, tool, arguments):
    result = call(tool, arguments)
    assert result.is_error is True
    message = result.content[0].text
    assert "must be an ISO date (2026-03-01)" in message and "got 'last week'" in message


def test_unknown_id_says_where_ids_come_from(call):
    meeting = call("get_meeting", {"meeting_id": "nope"})
    assert meeting.is_error is True
    assert "No meeting with meeting_id 'nope'" in meeting.content[0].text
    assert "list_meetings" in meeting.content[0].text

    page = call("get_confluence_doc", {"doc_id": "nope"})
    assert page.is_error is True and "search_confluence_docs" in page.content[0].text
    assert call("get_confluence_doc", {"doc_id": "d1"}).data["title"] == "Release process"


# ── Streamable HTTP ───────────────────────────────────────────────────────────

INITIALIZE = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}},
}
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def _initialize(monkeypatch, search, key, authorization=None):
    if key:
        monkeypatch.setenv("MCP_API_KEY", key)
    else:
        monkeypatch.delenv("MCP_API_KEY", raising=False)
    app = create_server(Settings.from_env(), search).http_app(path=MCP_PATH)
    headers = {**HEADERS, **({"Authorization": authorization} if authorization else {})}
    with TestClient(app) as client:
        return client.post(MCP_PATH, json=INITIALIZE, headers=headers)


def test_http_requires_the_bearer_key_when_one_is_configured(monkeypatch, search):
    assert _initialize(monkeypatch, search, "s3cret").status_code == 401
    assert _initialize(monkeypatch, search, "s3cret", "Bearer nope").status_code == 401
    assert _initialize(monkeypatch, search, "s3cret", "Bearer s3cret").status_code == 200


def test_http_is_open_without_a_key(monkeypatch, search):
    assert _initialize(monkeypatch, search, None).status_code == 200
