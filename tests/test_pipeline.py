"""Write path and read path together: what ingestion stores is what the
query service serves. Only the LLM, the embedder and Qdrant are faked."""

import pytest

from work_memory.core import CONFLUENCE, MEETINGS, NOTION
from work_memory.ingestion import pipeline
from work_memory.ingestion.models import Extraction, ExtractionMeta, MeetingNote, Page
from work_memory.ingestion.pipeline import EmptyContentError, ingest_document, ingest_meeting
from work_memory.query.search import KnowledgeSearch, UnknownSpaceError

NOTE = MeetingNote(
    id="not_1",
    title="Atlas weekly",
    date="2026-10-13T08:00:00Z",
    transcript="Me: [00:00] We ship the importer on Friday.\nLucie: [00:05] I will write the runbook.",
    notes="### Decisions\n- Ship on Friday",
    attendees=["Jane Doe", "Lucie Martin"],
    owner="Jane Doe",
    web_url="https://notes.granola.ai/d/x",
    updated_at="2026-10-13T09:00:00Z",
)

EXTRACTION = Extraction.from_llm(
    {
        "summary": "The importer ships on Friday.",
        "participants": ["Jane Doe", "Lucie Martin"],
        "decisions": ["Ship the importer on Friday"],
        "action_items": [{"owner": "Lucie Martin", "task": "Write the runbook", "due_date": "2026-10-16"}],
        "topics": ["importer"],
    }
)


DATE = "2026-10-01T00:00:00+00:00"


class NoReranker:
    def rerank(self, query, candidates, documents):
        return False


@pytest.fixture
def extraction_calls(monkeypatch):
    calls = []

    def fake_extract(**kwargs):
        calls.append(kwargs)
        return EXTRACTION, ExtractionMeta(model="fake/model", cost_usd=0.05)

    monkeypatch.setattr(pipeline, "extract_structure", fake_extract)
    return calls


@pytest.fixture
def search(memory_store, fake_embedder, settings):
    return KnowledgeSearch(settings, embedder=fake_embedder, store=memory_store, reranker=NoReranker())


def test_a_meeting_is_stored_and_served_back(memory_store, fake_embedder, search, extraction_calls):
    memory_store.ensure_collection(MEETINGS, fake_embedder.vector_size())

    stats = ingest_meeting(NOTE, fake_embedder, memory_store)

    assert stats == {"chunks": 1, "notes_chunks": 1, "extraction_model": "fake/model", "llm_cost_usd": 0.05}
    # The LLM is told who "Me:" is and when the meeting took place.
    assert extraction_calls[0]["owner"] == "Jane Doe" and extraction_calls[0]["date"] == NOTE.date

    meeting = search.get_meeting("not_1")
    assert meeting.decisions == ["Ship the importer on Friday"]
    assert meeting.action_items[0].model_dump() == {
        "owner": "Lucie Martin", "task": "Write the runbook", "due_date": "2026-10-16",
    }
    assert meeting.transcript == NOTE.transcript and meeting.granola_notes == NOTE.notes
    assert meeting.web_url == NOTE.web_url

    [listed] = search.list_entities(MEETINGS)
    assert (listed.meeting_id, listed.title, listed.origin) == ("not_1", "Atlas weekly", "granola")

    hits = search.search(MEETINGS, "importer runbook", top_k=5)
    assert {h.chunk_type for h in hits} <= {"summary", "raw", "notes"}
    assert all(h.meeting_id == "not_1" for h in hits)
    summary = next(h for h in hits if h.chunk_type == "summary")
    assert summary.decisions == ["Ship the importer on Friday"]


def test_reingesting_a_shorter_meeting_leaves_no_stale_chunk(memory_store, fake_embedder, search, extraction_calls):
    memory_store.ensure_collection(MEETINGS, fake_embedder.vector_size())
    ingest_meeting(NOTE, fake_embedder, memory_store)

    shorter = MeetingNote(id="not_1", title="Atlas weekly", date=NOTE.date, transcript="Me: [00:00] Cancelled.")
    ingest_meeting(shorter, fake_embedder, memory_store)

    meeting = search.get_meeting("not_1")
    assert meeting.transcript == "Me: [00:00] Cancelled." and meeting.granola_notes == ""
    _, content = memory_store.get_entity(MEETINGS, "not_1")
    assert [c["chunk_type"] for c in content] == ["raw"]  # the notes chunk is gone


def test_a_meeting_with_notes_only_is_extracted_from_its_notes(memory_store, fake_embedder, extraction_calls):
    memory_store.ensure_collection(MEETINGS, fake_embedder.vector_size())
    ingest_meeting(MeetingNote(id="n", title="t", date="", notes="- a decision"), fake_embedder, memory_store)
    assert extraction_calls[0]["transcript"] == "- a decision" and extraction_calls[0]["notes"] == ""


def test_an_empty_meeting_is_refused_before_any_llm_call(memory_store, fake_embedder, extraction_calls):
    with pytest.raises(EmptyContentError):
        ingest_meeting(MeetingNote(id="n", title="t", date="", transcript="  "), fake_embedder, memory_store)
    assert extraction_calls == []


def test_a_page_is_stored_and_served_back(memory_store, fake_embedder, search):
    memory_store.ensure_collection(CONFLUENCE, fake_embedder.vector_size())
    page = Page(
        id="p1", title="Release process", content="Releases go out on Tuesday.\nTag | Lucie", space="Eng_Home",
        source_path="eng/release.html", parent_path="eng", headings=["Release process", "Checklist"],
        updated_at="2026-10-01T00:00:00+00:00",
    )

    assert ingest_document(CONFLUENCE, page, fake_embedder, memory_store) == {"chunks": 1}

    doc = search.get_document(CONFLUENCE, "p1")
    assert doc.content_chunks == ["Releases go out on Tuesday.\nTag | Lucie"]
    assert (doc.space, doc.source_path, doc.parent_path) == ("Eng_Home", "eng/release.html", "eng")
    assert doc.headings == page.headings
    [hit, *_] = search.search(CONFLUENCE, "release tuesday")
    assert hit.doc_id == "p1" and hit.source_path == "eng/release.html"
    assert search.get_document(CONFLUENCE, "missing") is None

    with pytest.raises(EmptyContentError):
        ingest_document(CONFLUENCE, Page("p2", "Empty", "", "Eng_Home", "e.html", "", [], ""), fake_embedder, memory_store)


def test_one_query_searches_meetings_and_pages_together(memory_store, fake_embedder, search, extraction_calls):
    memory_store.ensure_collection(MEETINGS, fake_embedder.vector_size())
    memory_store.ensure_collection(CONFLUENCE, fake_embedder.vector_size())
    ingest_meeting(NOTE, fake_embedder, memory_store)
    page = Page("p1", "Importer runbook", "How to run the importer.", "Eng_Home", "eng/runbook.html", "eng", [], DATE)
    ingest_document(CONFLUENCE, page, fake_embedder, memory_store)

    # Notion was never ingested: it is skipped, not an error.
    hits = search.search_sources([MEETINGS, CONFLUENCE, NOTION], "importer", top_k=4)

    assert {h.source for h in hits} == {"meetings", "confluence"}
    assert hits[0].source != hits[1].source  # sources are interleaved, none can fill the list alone
    per_entity = {}
    for h in hits:
        key = (h.source, getattr(h, "meeting_id", None) or getattr(h, "doc_id", None))
        per_entity[key] = per_entity.get(key, 0) + 1
    assert max(per_entity.values()) <= 2

    assert search.list_entities(NOTION) == [] and search.get_document(NOTION, "x") is None


# ── Scoped search: "in the Confluence documentation of project X" ─────────────


@pytest.fixture
def two_spaces(memory_store, fake_embedder):
    memory_store.ensure_collection(CONFLUENCE, fake_embedder.vector_size())
    pages = [
        Page("a1", "Release process", "Atlas releases go out on Tuesday.", "Atlas_Home", "release.html", "", [], DATE),
        Page("a2", "On-call", "Atlas on-call rotation and release freeze.", "Atlas_Home", "oncall.html", "", [], DATE),
        Page("b1", "Release process", "Borealis releases go out on Friday.", "Borealis_Docs", "release.html", "", [], DATE),
    ]
    for page in pages:
        ingest_document(CONFLUENCE, page, fake_embedder, memory_store)


def test_a_search_scoped_to_a_space_returns_nothing_from_another(two_spaces, search):
    everywhere = search.search(CONFLUENCE, "release process", top_k=10)
    assert {h.space for h in everywhere} == {"Atlas_Home", "Borealis_Docs"}

    # The user says "the Atlas docs", not "Atlas_Home".
    scoped = search.search(CONFLUENCE, "release process", top_k=10, space="atlas")
    assert scoped and {h.space for h in scoped} == {"Atlas_Home"}
    assert {h.doc_id for h in scoped} <= {"a1", "a2"}


def test_a_listing_can_be_scoped_too(two_spaces, search):
    assert {p.doc_id for p in search.list_entities(CONFLUENCE, space="BOREALIS_DOCS")} == {"b1"}
    assert {p.space for p in search.list_entities(CONFLUENCE)} == {"Atlas_Home", "Borealis_Docs"}


@pytest.mark.parametrize(
    "name, problem",
    [("zephyr", "matches no space"), ("o", "matches several spaces"), ("  ", "matches no space")],
)
def test_an_unknown_or_ambiguous_space_lists_what_exists(two_spaces, search, name, problem):
    with pytest.raises(UnknownSpaceError) as error:
        search.resolve_space(CONFLUENCE, name)
    message = str(error.value)
    assert problem in message
    assert "'Atlas_Home' (2 pages)" in message and "'Borealis_Docs' (1 pages)" in message


def test_an_exact_name_wins_over_a_partial_match(memory_store, fake_embedder, search):
    memory_store.ensure_collection(CONFLUENCE, fake_embedder.vector_size())
    for doc_id, space in (("p1", "Atlas"), ("p2", "Atlas_Archive")):
        ingest_document(CONFLUENCE, Page(doc_id, "t", "text", space, "t.html", "", [], DATE), fake_embedder, memory_store)
    assert search.resolve_space(CONFLUENCE, "atlas") == "Atlas"


def test_a_space_of_a_source_never_ingested_is_an_error_not_an_empty_result(search):
    with pytest.raises(UnknownSpaceError, match="Available: none"):
        search.search(NOTION, "anything", space="atlas")


def test_spaces_are_counted_without_the_facet_index(two_spaces, memory_store, monkeypatch):
    def no_facet(*args, **kwargs):
        raise RuntimeError("no keyword index on space")

    monkeypatch.setattr(memory_store.client, "facet", no_facet)
    assert memory_store.spaces(CONFLUENCE) == {"Atlas_Home": 2, "Borealis_Docs": 1}
