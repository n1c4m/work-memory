import pytest

from work_memory.core.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _fresh_settings():
    """Settings are cached per process: each test reads its own environment."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings():
    return Settings.from_env()


class FakeEmbedder:
    """Deterministic 8-dim embeddings: bag of hashed characters."""

    dimensions = 8
    host = "http://fake"

    def _vec(self, text):
        v = [0.0] * self.dimensions
        for ch in text.lower():
            v[ord(ch) % self.dimensions] += 1.0
        return v if any(v) else [1.0] + [0.0] * (self.dimensions - 1)

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)

    def vector_size(self):
        return self.dimensions


@pytest.fixture
def fake_embedder():
    return FakeEmbedder()


@pytest.fixture
def memory_store(settings):
    from qdrant_client import QdrantClient

    from work_memory.core.store import VectorStore

    return VectorStore(settings, client=QdrantClient(":memory:"))
