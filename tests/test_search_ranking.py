"""Which candidates get a rerank call, and what that changes in the results."""

from work_memory.core.sources import MEETINGS
from work_memory.query.search import KnowledgeSearch


def chunk(meeting_id: str, index: int, text: str = "") -> dict:
    return {
        "source": "meetings",
        "meeting_id": meeting_id,
        "title": meeting_id,
        "chunk_type": "raw",
        "chunk_index": index,
        "text": text or f"{meeting_id} chunk {index}",
        "retrieval_score": 0.5,
        "_passage": text or f"{meeting_id} chunk {index}",
    }


def test_each_meeting_gets_its_slots_before_any_meeting_gets_more():
    long_meeting = [chunk("long", i) for i in range(10)]
    candidates = [*long_meeting, chunk("b", 0), chunk("c", 0), chunk("c", 1), chunk("c", 2)]

    head = KnowledgeSearch._rerank_head(candidates, size=6, cap=2)

    assert [(c["meeting_id"], c["chunk_index"]) for c in head] == [
        ("long", 0), ("long", 1), ("b", 0), ("c", 0), ("c", 1),  # two per meeting, in retrieval order
        ("long", 2),  # then the slot that is left goes to the next chunk
    ]


def test_a_head_larger_than_the_candidates_keeps_them_all():
    candidates = [chunk("a", i) for i in range(3)]
    assert KnowledgeSearch._rerank_head(candidates, size=12, cap=2) == [
        candidates[0], candidates[1], candidates[2]
    ]


class KeywordReranker:
    """Scores a passage 1.0 when it holds the keyword, 0.1 otherwise."""

    def __init__(self, keyword: str):
        self.keyword = keyword
        self.scored: list[str] = []

    def rerank(self, query, candidates, documents):
        for candidate, document in zip(candidates, documents, strict=True):
            self.scored.append(document)
            candidate["rerank_score"] = 1.0 if self.keyword in document else 0.1
        return True


def test_the_answer_behind_a_long_meeting_is_scored_and_comes_first(settings, monkeypatch):
    # Twelve chunks of one long meeting are retrieved ahead of the meeting
    # that holds the answer: exactly the rerank head.
    retrieved = [chunk("long", i) for i in range(settings.rerank_candidates)]
    retrieved.append(chunk("answer", 0, "33 of the 93 architecture questions are answered"))
    reranker = KeywordReranker("33 of the 93")
    search = KnowledgeSearch(settings, embedder=FakeQueryEmbedder(), store=object(), reranker=reranker)
    monkeypatch.setattr(search, "_ensure_indexes", lambda: None)
    monkeypatch.setattr(search, "_candidates", lambda *args: [dict(c) for c in retrieved])

    hits = search.search_sources([MEETINGS], "how many architecture questions are answered?")

    assert hits[0].meeting_id == "answer" and hits[0].rerank_score == 1.0
    assert [h.meeting_id for h in hits] == ["answer", "long", "long"]  # still two per meeting at most
    assert all(h.rerank_score is not None for h in hits)  # nothing unscored reaches the caller
    assert len(reranker.scored) == settings.rerank_candidates  # no extra rerank call


class FakeQueryEmbedder:
    def embed_query(self, query):
        return [0.0]

