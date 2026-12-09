import math

from work_memory.core import MEETINGS
from work_memory.query.rerank import score_from_response


def test_graded_score_from_logprobs():
    data = {"response": "yes", "logprobs": [{"top_logprobs": [
        {"token": "yes", "logprob": math.log(0.6)},
        {"token": "Yes", "logprob": math.log(0.1)},
        {"token": "no", "logprob": math.log(0.3)},
    ]}]}
    assert abs(score_from_response(data) - 0.7) < 1e-6


def test_verdict_fallback_without_logprobs():
    assert score_from_response({"response": "Yes"}) == 1.0
    assert score_from_response({"response": "no"}) == 0.0


def _search(memory_store, fake_embedder, settings, rerank_scores=None):
    from work_memory.query.search import KnowledgeSearch

    class FakeReranker:
        def rerank(self, query, candidates, documents):
            if rerank_scores is None:
                return False
            for c in candidates:
                c["rerank_score"] = rerank_scores(c)
            return True

    return KnowledgeSearch(settings, embedder=fake_embedder, store=memory_store, reranker=FakeReranker())


def _seed(memory_store, fake_embedder):
    from test_store import _meeting_points

    memory_store.ensure_collection(MEETINGS, 8)
    memory_store.replace_entity(MEETINGS, "a", _meeting_points(fake_embedder, "a", "2026-10-01T00:00:00Z", 6, "atlas"))
    memory_store.replace_entity(MEETINGS, "b", _meeting_points(fake_embedder, "b", "2026-03-01T00:00:00Z", 6, "atlas"))
    memory_store.replace_entity(MEETINGS, "c", _meeting_points(fake_embedder, "c", "2026-10-02T00:00:00Z", 6, "budget"))


def test_top_k_and_diversity(memory_store, fake_embedder, settings, monkeypatch):
    _seed(memory_store, fake_embedder)
    s = _search(memory_store, fake_embedder, settings)
    results = s.search(MEETINGS, "atlas", top_k=6)
    assert len(results) == 6
    per = {}
    for r in results:
        per[r.meeting_id] = per.get(r.meeting_id, 0) + 1
    assert max(per.values()) <= settings.max_results_per_entity


def test_rerank_order_and_date_filter(memory_store, fake_embedder, settings, monkeypatch):
    import dataclasses

    _seed(memory_store, fake_embedder)
    settings = dataclasses.replace(settings, rerank_candidates=50)
    s = _search(memory_store, fake_embedder, settings,
                rerank_scores=lambda c: 0.9 if c["meeting_id"] == "c" else 0.1)
    results = s.search(MEETINGS, "atlas", top_k=3)
    assert results[0].meeting_id == "c"
    assert results[0].rerank_score == 0.9 and "rerank_score" in results[0].public()
    dated = s.search(MEETINGS, "atlas", top_k=10, date_from="2026-09-01")
    assert {r.meeting_id for r in dated} <= {"a", "c"}


def test_get_meeting_returns_full_transcript(memory_store, fake_embedder, settings, monkeypatch):
    _seed(memory_store, fake_embedder)
    s = _search(memory_store, fake_embedder, settings)
    m = s.get_meeting("a")
    assert m.transcript == "full transcript"
    assert "transcript" not in s.get_meeting("a", include_transcript=False).public()
    assert s.get_meeting("missing") is None


def test_only_the_head_is_reranked(memory_store, fake_embedder, settings, monkeypatch):
    import dataclasses

    _seed(memory_store, fake_embedder)
    settings = dataclasses.replace(settings, rerank_candidates=4)
    seen = []
    s = _search(memory_store, fake_embedder, settings,
                rerank_scores=lambda c: seen.append(c) or 0.5)
    results = s.search(MEETINGS, "atlas", top_k=3)
    assert len(seen) == 7  # max(rerank_candidates, top_k + 4)
    assert len(results) == 3


def _reranker(settings, monkeypatch, call_durations, budget_s):
    """Reranker on a fake clock: call i takes call_durations[i] seconds."""
    import dataclasses
    from types import SimpleNamespace

    from work_memory.query import rerank

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(rerank, "time", SimpleNamespace(monotonic=lambda: clock.now))
    reranker = rerank.Reranker(
        dataclasses.replace(settings, rerank_model="fake", rerank_budget_s=budget_s, rerank_concurrency=1)
    )
    durations = iter(call_durations)
    timeouts = []

    def score(client, query, document, timeout):
        timeouts.append(timeout)
        clock.now += next(durations)
        return 0.5

    reranker._score = score
    return reranker, timeouts


def test_cold_model_load_does_not_consume_the_rerank_budget(settings, monkeypatch):
    # The first call loads the model (60s), far beyond the 10s budget.
    reranker, _ = _reranker(settings, monkeypatch, [60, 1, 1, 1, 1, 1], budget_s=10)
    candidates = [{} for _ in range(6)]
    assert reranker.rerank("q", candidates, ["doc"] * 6) is True
    assert [c["rerank_score"] for c in candidates] == [0.5] * 6


def test_rerank_budget_bounds_the_remaining_calls(settings, monkeypatch):
    from work_memory.query import rerank

    reranker, timeouts = _reranker(settings, monkeypatch, [1, 4, 4, 4], budget_s=10)
    candidates = [{} for _ in range(6)]
    assert reranker.rerank("q", candidates, ["doc"] * 6) is True
    assert [c["rerank_score"] for c in candidates] == [0.5, 0.5, 0.5, 0.5, None, None]
    # Each call may only run for what is left of the budget.
    assert timeouts == [rerank.COLD_TIMEOUT_S, 10, 6, 2]
