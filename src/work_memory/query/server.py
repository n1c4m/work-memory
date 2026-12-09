"""
Query service entry point (`work-memory-query`).

QUERY_MODE selects what is served:
  combined   REST API + MCP over Streamable HTTP, sharing one search engine (default)
  rest       REST API only
  mcp-http   MCP over Streamable HTTP only
  mcp-stdio  MCP over stdio (Claude Desktop launches it natively)
"""

from __future__ import annotations

import logging
import sys
import threading
from typing import Literal

from work_memory.core import Settings, get_settings
from work_memory.core.config import ConfigError
from work_memory.query.search import KnowledgeSearch

logger = logging.getLogger(__name__)


def serve_rest(settings: Settings, search: KnowledgeSearch) -> None:
    import uvicorn

    from work_memory.query.rest_api import create_app

    server = settings.server
    logger.info("Starting REST API on %s:%d", server.rest_host, server.rest_port)
    uvicorn.run(create_app(settings, search), host=server.rest_host, port=server.rest_port, log_level="info")


def serve_mcp(settings: Settings, search: KnowledgeSearch, transport: Literal["stdio", "http"]) -> None:
    from work_memory.query import mcp_server

    mcp_server.run(mcp_server.create_server(settings, search), settings, transport)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,  # stdout belongs to the MCP stdio transport
    )
    try:
        settings = get_settings()
    except ConfigError as e:
        sys.exit(f"Configuration error: {e}")

    mode = settings.server.mode
    logger.info("Starting Work Memory query service (QUERY_MODE=%s)", mode)
    search = KnowledgeSearch(settings)

    if mode == "rest":
        serve_rest(settings, search)
    elif mode == "mcp-stdio":
        serve_mcp(settings, search, "stdio")
    elif mode == "mcp-http":
        serve_mcp(settings, search, "http")
    else:  # combined
        threading.Thread(target=serve_rest, args=(settings, search), daemon=True).start()
        serve_mcp(settings, search, "http")


if __name__ == "__main__":
    main()
