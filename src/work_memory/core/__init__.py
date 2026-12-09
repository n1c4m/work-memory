"""
core — code shared by the ingestion and query services.

Everything that touches Qdrant, Ollama embeddings and the BM25 sparse encoder
lives here so both services stay in lockstep (same schema, same vectors,
same payload fields).
"""

from work_memory.core.config import Settings, get_settings
from work_memory.core.sources import CONFLUENCE, MEETINGS, NOTION, SOURCES, SourceSpec

__all__ = [
    "Settings",
    "get_settings",
    "SourceSpec",
    "MEETINGS",
    "CONFLUENCE",
    "NOTION",
    "SOURCES",
]
