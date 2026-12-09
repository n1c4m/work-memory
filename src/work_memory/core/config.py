"""
Configuration — every environment variable is read here, once.

`Settings.from_env()` parses and validates the whole environment and returns
frozen dataclasses; the rest of the code receives settings objects and never
touches `os.environ`. A malformed value raises `ConfigError` naming the
variable, at startup rather than in the middle of a run.

Settings are grouped by concern:
  Settings            shared: Ollama, Qdrant, retrieval, data directory
    .llm              extraction LLM (ingestion)
    .granola          Granola public API (ingestion)
    .exports          Confluence / Notion HTML exports (ingestion)
    .server           MCP and REST servers (query)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

QUERY_MODES = ("combined", "rest", "mcp-stdio", "mcp-http")

QUERY_INSTRUCTION = (
    "Given a question about past meetings or internal documentation, "
    "retrieve passages that answer it"
)


class ConfigError(ValueError):
    """An environment variable holds a value that cannot be used."""


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_int(name: str, default: int, minimum: int | None = None) -> int:
    raw = _env(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from None
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def _env_optional_int(name: str, minimum: int = 1) -> int | None:
    return _env_int(name, 0, minimum) if _env(name) else None


def _env_optional_float(name: str) -> float | None:
    raw = _env(name)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None


def _env_float(name: str, default: float) -> float:
    value = _env_optional_float(name)
    return default if value is None else value


def _env_bool(name: str, default: bool) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be true or false, got {raw!r}")


def _env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = _env(name, default).lower()
    if value not in choices:
        raise ConfigError(f"{name} must be one of {', '.join(choices)}; got {value!r}")
    return value


@dataclass(frozen=True)
class LLMSettings:
    """LLM used to extract decisions, action items and topics from a meeting."""

    provider: str
    model: str
    # Passed to each call. Empty: the provider's own variable is used.
    api_key: str
    api_base: str
    max_tokens: int
    # None: the provider default (recent models reject any other value).
    temperature: float | None
    reasoning_effort: str
    # None: the default fallback of the provider. "": no fallback.
    fallback_model: str | None
    max_input_chars: int
    owner_name: str
    extra_context: str
    cache_dir: Path

    @classmethod
    def from_env(cls, data_dir: Path) -> LLMSettings:
        provider = _env("LLM_PROVIDER", "anthropic").lower()
        api_base = _env("LLM_API_BASE")
        if provider == "mammouth" and not api_base:
            api_base = "https://api.mammouth.ai/v1"
        cache_dir = _env("EXTRACTION_CACHE_DIR")
        return cls(
            provider=provider,
            model=_env("LLM_MODEL", "claude-sonnet-5-5"),
            api_key=_env("LLM_API_KEY"),
            api_base=api_base,
            max_tokens=_env_int("LLM_MAX_TOKENS", 16000, minimum=1),
            temperature=_env_optional_float("LLM_TEMPERATURE"),
            reasoning_effort=_env("LLM_REASONING_EFFORT", "low"),
            fallback_model=_env("LLM_FALLBACK_MODEL") if "LLM_FALLBACK_MODEL" in os.environ else None,
            max_input_chars=_env_int("EXTRACTION_MAX_CHARS", 400_000, minimum=1),
            owner_name=_env("NOTE_OWNER_NAME"),
            extra_context=_env("EXTRACTION_CONTEXT"),
            cache_dir=Path(cache_dir) if cache_dir else data_dir / "extractions",
        )


@dataclass(frozen=True)
class GranolaSettings:
    api_key: str
    api_base: str
    # Folder *name* to sync. Empty: every meeting of the account.
    folder: str

    @classmethod
    def from_env(cls) -> GranolaSettings:
        return cls(
            api_key=_env("GRANOLA_API_KEY"),
            api_base=_env("GRANOLA_API_BASE", "https://public-api.granola.ai").rstrip("/"),
            folder=_env("GRANOLA_FOLDER"),
        )


@dataclass(frozen=True)
class ExportSettings:
    """Default folders and per-run caps of the HTML export commands."""

    confluence_dir: str
    confluence_max_files: int | None
    notion_dir: str
    notion_max_files: int | None

    @classmethod
    def from_env(cls) -> ExportSettings:
        return cls(
            confluence_dir=_env("CONFLUENCE_EXPORT_DIR"),
            confluence_max_files=_env_optional_int("CONFLUENCE_INGEST_MAX_FILES"),
            notion_dir=_env("NOTION_EXPORT_DIR"),
            notion_max_files=_env_optional_int("NOTION_INGEST_MAX_FILES"),
        )


@dataclass(frozen=True)
class ServerSettings:
    mode: str
    # Loopback by default: neither server is reachable from the network
    # unless a host is set explicitly (the Docker image sets 0.0.0.0 and
    # Compose publishes the ports on 127.0.0.1 only).
    rest_host: str
    rest_port: int
    rest_api_key: str
    cors_origins: tuple[str, ...]
    mcp_host: str
    mcp_port: int
    mcp_api_key: str  # Bearer token of the MCP HTTP endpoint (empty: open)

    @classmethod
    def from_env(cls) -> ServerSettings:
        origins = _env("REST_CORS_ORIGINS", "https://chat.openai.com,https://chatgpt.com")
        if _env("QUERY_MODE") == "mcp-sse":
            raise ConfigError(
                "QUERY_MODE=mcp-sse was removed in 2.0: the server speaks Streamable HTTP. "
                "Use QUERY_MODE=mcp-http and point the client at http://<host>:<port>/mcp"
            )
        return cls(
            mode=_env_choice("QUERY_MODE", "combined", QUERY_MODES),
            rest_host=_env("REST_HOST", "127.0.0.1"),
            rest_port=_env_int("REST_PORT", 8081, minimum=1),
            rest_api_key=_env("REST_API_KEY"),
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()),
            mcp_host=_env("MCP_HOST", "127.0.0.1"),
            mcp_port=_env_int("MCP_PORT", 8080, minimum=1),
            mcp_api_key=_env("MCP_API_KEY"),
        )


@dataclass(frozen=True)
class Settings:
    ollama_host: str
    embed_model: str
    embed_dimensions: int
    embed_batch_size: int
    embed_query_instruction: str

    qdrant_host: str
    qdrant_port: int
    meetings_collection: str
    confluence_collection: str
    notion_collection: str

    rerank_model: str
    rerank_candidates: int
    rerank_top_k: int
    rerank_concurrency: int
    rerank_max_chars: int
    rerank_budget_s: float
    max_results_per_entity: int

    # Sync state and extraction cache.
    data_dir: Path

    llm: LLMSettings
    granola: GranolaSettings
    exports: ExportSettings
    server: ServerSettings

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = Path(_env("DATA_DIR", "data"))
        return cls(
            ollama_host=_env("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
            embed_model=_env("OLLAMA_EMBED_MODEL", "qwen3-embedding:4b"),
            embed_dimensions=_env_int("EMBED_DIMENSIONS", 1024, minimum=1),
            embed_batch_size=_env_int("EMBED_BATCH_SIZE", 16, minimum=1),
            # Qwen3-Embedding is instruction-aware on the query side only
            # (documents are embedded as-is). Disable with EMBED_QUERY_INSTRUCTION=false.
            embed_query_instruction=(
                QUERY_INSTRUCTION if _env_bool("EMBED_QUERY_INSTRUCTION", True) else ""
            ),
            qdrant_host=_env("QDRANT_HOST", "localhost"),
            qdrant_port=_env_int("QDRANT_PORT", 6333, minimum=1),
            meetings_collection=_env("QDRANT_COLLECTION", "meetings"),
            confluence_collection=_env("QDRANT_CONFLUENCE_COLLECTION", "confluence_docs"),
            notion_collection=_env("QDRANT_NOTION_COLLECTION", "notion_docs"),
            rerank_model=_env("OLLAMA_RERANK_MODEL", "dengcao/Qwen3-Reranker-4B:Q5_K_M"),
            # Each rerank call costs ~1-4s on Apple Silicon: keep this small.
            rerank_candidates=_env_int("RERANK_CANDIDATES", 12, minimum=1),
            rerank_top_k=_env_int("RERANK_TOP_K", 5, minimum=1),
            rerank_concurrency=_env_int("RERANK_CONCURRENCY", 4, minimum=1),
            rerank_max_chars=_env_int("RERANK_MAX_CHARS", 1200, minimum=1),
            # Wall-clock budget for reranking; unscored candidates keep their
            # hybrid-retrieval order after the scored ones.
            rerank_budget_s=_env_float("RERANK_BUDGET_S", 25.0),
            max_results_per_entity=_env_int("MAX_RESULTS_PER_ENTITY", 2, minimum=1),
            data_dir=data_dir,
            llm=LLMSettings.from_env(data_dir),
            granola=GranolaSettings.from_env(),
            exports=ExportSettings.from_env(),
            server=ServerSettings.from_env(),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
