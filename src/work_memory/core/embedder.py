"""
Ollama embedding client (shared by ingestion and query).

- Uses /api/embed with list input (one HTTP call per batch).
- Truncates to EMBED_DIMENSIONS (Matryoshka truncation; cosine distance
  makes re-normalization unnecessary).
- Raises on failure: never returns placeholder vectors, so a failed embed
  fails the ingestion of that entity instead of silently storing garbage.
- Retries only what can succeed on a second try (network errors, HTTP 429
  and 5xx). A 4xx such as an unknown model fails at once.
"""

from __future__ import annotations

import logging
import socket
import time
from urllib.parse import urlparse

import httpx

from work_memory.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
TIMEOUT_S = 300


def resolve_ollama_host(host: str) -> str:
    """Fall back to localhost when host.docker.internal is not resolvable
    (i.e. when running natively, e.g. the stdio MCP server)."""
    if "host.docker.internal" not in host:
        return host
    try:
        socket.gethostbyname(urlparse(host).hostname or "")
        return host
    except OSError:
        fallback = host.replace("host.docker.internal", "localhost")
        logger.warning("OLLAMA_HOST %s not resolvable; using %s", host, fallback)
        return fallback


class EmbeddingError(RuntimeError):
    pass


def _is_transient(error: Exception) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return status == 429 or status >= 500
    return isinstance(error, httpx.TransportError)


def _describe(error: Exception) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        body = error.response.text.strip()[:200]
        return f"HTTP {error.response.status_code} {body}".strip()
    return f"{type(error).__name__}: {error}"


class Embedder:
    def __init__(self, settings: Settings | None = None, client: httpx.Client | None = None):
        self.settings = settings or get_settings()
        self._client = client or httpx.Client(timeout=TIMEOUT_S)
        self.host = resolve_ollama_host(self.settings.ollama_host)
        self.model = self.settings.embed_model
        self.dimensions = self.settings.embed_dimensions
        self.batch_size = max(1, self.settings.embed_batch_size)

    def _post_embed(self, inputs: list[str]) -> list[list[float]]:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._client.post(
                    f"{self.host}/api/embed",
                    json={"model": self.model, "input": inputs, "truncate": True},
                )
                response.raise_for_status()
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                if not _is_transient(e):
                    raise EmbeddingError(f"Embedding failed: {_describe(e)}") from e
                if attempt == MAX_ATTEMPTS:
                    raise EmbeddingError(
                        f"Embedding failed after {MAX_ATTEMPTS} attempts: {_describe(e)}"
                    ) from e
                wait = 2 ** (attempt - 1)
                logger.warning(
                    "Embedding call failed (%s), attempt %d/%d, retrying in %ds",
                    _describe(e), attempt, MAX_ATTEMPTS, wait,
                )
                time.sleep(wait)

        vectors = response.json()["embeddings"]
        if len(vectors) != len(inputs):
            raise EmbeddingError(
                f"Ollama returned {len(vectors)} vectors for {len(inputs)} inputs"
            )
        return [v[: self.dimensions] for v in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, self.batch_size):
            vectors.extend(self._post_embed(texts[start : start + self.batch_size]))
            done = min(start + self.batch_size, total)
            if total > self.batch_size:
                logger.info("Embedding progress: %d/%d", done, total)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        instruction = self.settings.embed_query_instruction
        query = f"Instruct: {instruction}\nQuery: {text}" if instruction else text
        return self._post_embed([query])[0]

    def vector_size(self) -> int:
        return len(self._post_embed(["dimension probe"])[0])

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=10) as client:
                response = client.get(f"{self.host}/api/tags")
                response.raise_for_status()
                names = [m.get("name", "") for m in response.json().get("models", [])]
            base = self.model.split(":")[0]
            if not any(n == self.model or n.split(":")[0] == base for n in names):
                logger.error("Model '%s' not found in Ollama. Available: %s", self.model, names)
                return False
            logger.info("Ollama OK — model '%s' available", self.model)
            return True
        except Exception as e:  # noqa: BLE001 — any failure means "not healthy"
            logger.error("Ollama health check failed: %s", e)
            return False
