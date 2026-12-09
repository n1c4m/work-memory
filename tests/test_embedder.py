import httpx
import pytest

from work_memory.core import embedder as embedder_module
from work_memory.core.embedder import MAX_ATTEMPTS, Embedder, EmbeddingError


def _embedder(settings, monkeypatch, responses):
    """Embedder whose HTTP calls are answered in order by `responses`."""
    sleeps, requests = [], []
    monkeypatch.setattr(embedder_module.time, "sleep", sleeps.append)
    queue = iter(responses)

    def handler(request):
        requests.append(request)
        outcome = next(queue)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Embedder(settings, client=client), requests, sleeps


def _ok(n=1):
    return httpx.Response(200, json={"embeddings": [[0.1] * 4096] * n})


def test_vectors_are_truncated_to_the_configured_dimensions(settings, monkeypatch):
    embedder, requests, _ = _embedder(settings, monkeypatch, [_ok(2)])
    vectors = embedder.embed_documents(["a", "b"])
    assert [len(v) for v in vectors] == [settings.embed_dimensions] * 2
    assert len(requests) == 1  # one HTTP call per batch


def test_unknown_model_fails_at_once(settings, monkeypatch):
    not_found = httpx.Response(404, json={"error": "model \"nope\" not found"})
    embedder, requests, sleeps = _embedder(settings, monkeypatch, [not_found])
    with pytest.raises(EmbeddingError, match="HTTP 404 .*not found"):
        embedder.embed_query("hello")
    assert len(requests) == 1 and sleeps == []


def test_transient_failures_are_retried(settings, monkeypatch):
    outcomes = [httpx.ConnectError("refused"), httpx.Response(503), _ok()]
    embedder, requests, sleeps = _embedder(settings, monkeypatch, outcomes)
    assert len(embedder.embed_query("hello")) == settings.embed_dimensions
    assert len(requests) == 3 and sleeps == [1, 2]


def test_gives_up_after_max_attempts_without_a_final_sleep(settings, monkeypatch):
    embedder, requests, sleeps = _embedder(settings, monkeypatch, [httpx.Response(503)] * MAX_ATTEMPTS)
    with pytest.raises(EmbeddingError, match=f"after {MAX_ATTEMPTS} attempts: HTTP 503"):
        embedder.embed_query("hello")
    assert len(requests) == MAX_ATTEMPTS and sleeps == [1, 2]


def test_wrong_vector_count_is_an_error(settings, monkeypatch):
    embedder, requests, _ = _embedder(settings, monkeypatch, [_ok(1)])
    with pytest.raises(EmbeddingError, match="1 vectors for 2 inputs"):
        embedder.embed_documents(["a", "b"])
    assert len(requests) == 1
