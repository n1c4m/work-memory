from pathlib import Path

import pytest

from work_memory.core.config import ConfigError, Settings

ALL_VARIABLES = (
    "DATA_DIR", "EXTRACTION_CACHE_DIR", "LLM_PROVIDER", "LLM_MODEL", "LLM_API_KEY", "LLM_API_BASE",
    "LLM_FALLBACK_MODEL", "LLM_TEMPERATURE", "QUERY_MODE", "REST_HOST", "MCP_HOST", "REST_API_KEY",
    "REST_CORS_ORIGINS", "MCP_API_KEY", "RERANK_BUDGET_S", "EMBED_DIMENSIONS", "EMBED_QUERY_INSTRUCTION",
    "CONFLUENCE_INGEST_MAX_FILES",
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in ALL_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_defaults_match_the_documented_setup():
    settings = Settings.from_env()
    assert (settings.llm.provider, settings.llm.model) == ("anthropic", "claude-sonnet-5-5")
    assert settings.llm.temperature is None and settings.llm.fallback_model is None
    assert settings.llm.cache_dir == Path("data") / "extractions"
    assert settings.exports.confluence_max_files is None
    assert settings.server.mode == "combined"


def test_servers_listen_on_loopback_unless_told_otherwise(monkeypatch):
    server = Settings.from_env().server
    assert (server.rest_host, server.mcp_host) == ("127.0.0.1", "127.0.0.1")
    monkeypatch.setenv("MCP_HOST", "0.0.0.0")
    assert Settings.from_env().server.mcp_host == "0.0.0.0"


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("EMBED_DIMENSIONS", "big", "EMBED_DIMENSIONS must be an integer, got 'big'"),
        ("EMBED_DIMENSIONS", "0", "EMBED_DIMENSIONS must be >= 1, got 0"),
        ("RERANK_BUDGET_S", "fast", "RERANK_BUDGET_S must be a number"),
        ("LLM_TEMPERATURE", "warm", "LLM_TEMPERATURE must be a number"),
        ("EMBED_QUERY_INSTRUCTION", "maybe", "EMBED_QUERY_INSTRUCTION must be true or false"),
        ("QUERY_MODE", "sse", "QUERY_MODE must be one of combined, rest, mcp-stdio, mcp-http"),
        ("QUERY_MODE", "mcp-sse", "mcp-sse was removed in 2.0.*Use QUERY_MODE=mcp-http"),
        ("CONFLUENCE_INGEST_MAX_FILES", "-3", "CONFLUENCE_INGEST_MAX_FILES must be >= 1"),
    ],
)
def test_a_malformed_value_names_its_variable(monkeypatch, name, value, message):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError, match=message):
        Settings.from_env()


def test_empty_fallback_model_means_no_fallback(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "")
    assert Settings.from_env().llm.fallback_model == ""  # set but empty: disabled, not "default"


def test_derived_values(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "/srv/mm")
    monkeypatch.setenv("LLM_PROVIDER", "Mammouth")
    monkeypatch.setenv("REST_CORS_ORIGINS", "https://a.example, https://b.example,")
    settings = Settings.from_env()
    assert settings.llm.cache_dir == Path("/srv/mm/extractions")
    assert settings.llm.api_base == "https://api.mammouth.ai/v1"
    assert settings.server.cors_origins == ("https://a.example", "https://b.example")
