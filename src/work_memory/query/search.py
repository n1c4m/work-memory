"""
Search — hybrid retrieval + reranking over every source.

One engine for all sources (meetings, Confluence, Notion): a source is a
`SourceSpec`, and adding one does not add a method here. Shared by the MCP
server and the REST API.

Pipeline of a search:
  1. Embed the query (Qwen3 instruction-aware query embedding) + BM25 terms
  2. Per source, a Qdrant hybrid query: dense + sparse prefetch fused with
     RRF (dense-only on legacy v1 collections), optional date-range filter
  3. Interleave the sources' candidates by rank (one source: nothing to do)
  4. Rerank the head with Qwen3-Reranker (graded P(yes))
  5. Diversify (at most MAX_RESULTS_PER_ENTITY hits per meeting / page)
  6. Return top_k
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from itertools import zip_longest

import httpx
from qdrant_client import models as qm

from work_memory.core import MEETINGS, SOURCES, Settings, SourceSpec, get_settings
from work_memory.core.embedder import Embedder
from work_memory.core.sparse import encode_query
from work_memory.core.store import VectorStore, date_filter, space_filter
from work_memory.query.models import (
    HIT_MODELS,
    SUMMARY_MODELS,
    Document,
    Health,
    Hit,
    Meeting,
    Result,
)
from work_memory.query.rerank import Reranker

logger = logging.getLogger(__name__)

MAX_TOP_K = 50


def _entity(candidate: dict) -> tuple[str, str]:
    """The meeting or page a candidate passage belongs to."""
    spec = SOURCES[candidate["source"]]
    return spec.key, str(candidate.get(spec.id_field) or "")


class UnknownSpaceError(ValueError):
    """The requested space names no space of the source, or several."""


class KnowledgeSearch:
    """Search engine over the indexed sources."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
    ):
        self.settings = settings or get_settings()
        self.embedder = embedder or Embedder(self.settings)
        self.store = store or VectorStore(self.settings)
        self.reranker = reranker or Reranker(self.settings)
        self._indexes_checked = False

    def _ensure_indexes(self) -> None:
        if self._indexes_checked:
            return
        for spec in SOURCES.values():
            try:
                self.store.ensure_indexes(spec)
            except Exception as e:  # noqa: BLE001 — an index is an optimisation: never block on it
                logger.warning("Index check failed for %s: %s", spec.key, e)
        self._indexes_checked = True

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        spec: SourceSpec,
        query: str,
        top_k: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        space: str | None = None,
    ) -> list[Hit]:
        """Search one source, optionally inside one of its spaces."""
        conditions = self._date_conditions(date_from, date_to)
        if space:
            conditions.append(space_filter(self.resolve_space(spec, space)))
        return self._search([spec], query, top_k, conditions)

    def search_sources(
        self,
        specs: Sequence[SourceSpec],
        query: str,
        top_k: int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[Hit]:
        """Search several sources and return one ranked list.

        Fused scores from two collections are not comparable (each comes from
        the ranks inside its own collection), so candidates are interleaved by
        rank, one source after the other, and the reranker, which scores every
        passage against the query on the same scale, decides the final order.
        Without a reranker the interleaved order is kept.
        """
        return self._search(specs, query, top_k, self._date_conditions(date_from, date_to))

    def resolve_space(self, spec: SourceSpec, name: str) -> str:
        """The space a user-given name designates.

        People say "the Atlas documentation", not "Atlas_Home": the name is
        matched without case, exactly first, then as a part of a space name.
        Anything but exactly one match is an error that lists the spaces, so
        the caller can choose instead of searching the wrong one.
        """
        spaces = self.store.spaces(spec) if self.store.exists(spec) else {}
        wanted = name.strip().casefold()
        matches = [s for s in spaces if s.casefold() == wanted]
        if not matches:
            matches = [s for s in spaces if wanted and wanted in s.casefold()]
        if len(matches) == 1:
            return matches[0]
        available = ", ".join(f"{s!r} ({n} pages)" for s, n in sorted(spaces.items())) or "none"
        problem = "matches several spaces" if matches else "matches no space"
        raise UnknownSpaceError(f"space {name!r} {problem} of {spec.key}. Available: {available}")

    @staticmethod
    def _date_conditions(date_from: str | None, date_to: str | None) -> list[qm.Condition]:
        condition = date_filter(date_from, date_to)
        return [condition] if condition is not None else []

    def _search(
        self,
        specs: Sequence[SourceSpec],
        query: str,
        top_k: int | None,
        conditions: list[qm.Condition],
    ) -> list[Hit]:
        self._ensure_indexes()
        final_k = max(1, min(top_k or self.settings.rerank_top_k, MAX_TOP_K))
        # Retrieve wide (cheap) so diversity filtering has material, but only
        # rerank the head (each rerank call is an LLM forward pass).
        n_retrieve = max(30, final_k * 3)
        n_rerank = max(self.settings.rerank_candidates, final_k + 4)

        query_filter = qm.Filter(must=conditions) if conditions else None
        dense, sparse = self.embedder.embed_query(query), encode_query(query)

        per_source = [
            self._candidates(spec, dense, sparse, n_retrieve, query_filter) for spec in specs
        ]
        candidates = [c for group in zip_longest(*per_source) for c in group if c is not None]
        for rank, candidate in enumerate(candidates):
            candidate["_rank"] = rank

        cap = max(1, self.settings.max_results_per_entity)
        head = self._rerank_head(candidates, n_rerank, cap)
        if self.reranker.rerank(query, head, [c["_passage"] for c in head]):
            candidates.sort(
                key=lambda c: (
                    -(c["rerank_score"] if c.get("rerank_score") is not None else -1.0),
                    c["_rank"],
                )
            )

        results: list[Hit] = []
        per_entity: dict[tuple[str, str], int] = {}
        for c in candidates:
            entity = _entity(c)
            if per_entity.get(entity, 0) >= cap:
                continue
            per_entity[entity] = per_entity.get(entity, 0) + 1
            results.append(HIT_MODELS[c["source"]].model_validate(c))
            if len(results) >= final_k:
                break
        logger.info(
            "search %s: %d candidates → %d results (q=%r)",
            "+".join(spec.key for spec in specs), len(candidates), len(results), query[:80],
        )
        return results

    @staticmethod
    def _rerank_head(candidates: list[dict], size: int, cap: int) -> list[dict]:
        """The candidates that get a rerank call: breadth before depth.

        Rerank calls are the scarce resource, and a result list keeps at most
        `cap` passages per meeting or page. A long meeting that matches the
        query can fill the whole head with its own chunks: all but `cap` are
        then discarded, and the meeting that holds the answer, a few ranks
        further down, is never scored. So the first `cap` chunks of each
        entity go first, in retrieval order, and the remaining chunks only
        take the slots that are left.
        """
        taken: dict[tuple[str, str], int] = {}
        first, extra = [], []
        for candidate in candidates:
            entity = _entity(candidate)
            if taken.get(entity, 0) < cap:
                taken[entity] = taken.get(entity, 0) + 1
                first.append(candidate)
            else:
                extra.append(candidate)
        return (first + extra)[:size]

    def _candidates(
        self,
        spec: SourceSpec,
        dense: list[float],
        sparse: tuple[list[int], list[float]],
        limit: int,
        query_filter: qm.Filter | None,
    ) -> list[dict]:
        """Hybrid retrieval in one source, as plain dicts in retrieval order."""
        if not self.store.exists(spec):  # a source that was never ingested
            return []
        hits = self.store.hybrid_search(
            spec, dense=dense, sparse=sparse, limit=limit, query_filter=query_filter
        )
        candidates = []
        for hit in hits:
            payload = hit.payload or {}
            chunk_type = payload.get("chunk_type", "")
            candidate = {
                "source": spec.key,
                spec.id_field: payload.get(spec.id_field, ""),
                "title": payload.get("title", ""),
                "date": payload.get("date", ""),
                "chunk_type": chunk_type,
                "text": payload.get("text", ""),
                "retrieval_score": round(hit.score, 4),
            }
            if spec is MEETINGS:
                candidate["attendees"] = payload.get("attendees", [])
            extra = spec.summary_hit_fields if chunk_type == "summary" else spec.content_hit_fields
            for key in extra:
                if key in payload:
                    candidate[key] = payload[key]
            # What the reranker reads: the passage with the title and date it
            # may never mention itself.
            date = (candidate["date"] or "")[:10]
            candidate["_passage"] = (
                f"{spec.label}: {candidate['title']}" + (f" ({date})" if date else "")
                + f"\n{candidate['text']}"
            )
            candidates.append(candidate)
        return candidates

    def list_entities(
        self,
        spec: SourceSpec,
        limit: int = 20,
        date_from: str | None = None,
        date_to: str | None = None,
        space: str | None = None,
    ) -> list[Result]:
        """Entities of one source, most recent first, optionally of one space."""
        self._ensure_indexes()
        if space:
            space = self.resolve_space(spec, space)
        if not self.store.exists(spec):
            return []
        rows = self.store.list_entities(
            spec, limit=limit, date_from=date_from, date_to=date_to, space=space or None
        )
        return [SUMMARY_MODELS[spec.key].model_validate(row) for row in rows]

    def get_meeting(self, meeting_id: str, include_transcript: bool = True) -> Meeting | None:
        if not self.store.exists(MEETINGS):
            return None
        summary, content = self.store.get_entity(MEETINGS, meeting_id)
        if not summary:
            return None
        meeting = {
            "meeting_id": meeting_id,
            "title": summary.get("title", ""),
            "date": summary.get("date", ""),
            "web_url": summary.get("web_url", ""),
            "attendees": summary.get("attendees", []),
            "participants": summary.get("participants", []),
            "people_mentioned": summary.get("people_mentioned", []),
            "summary": summary.get("summary") or summary.get("text", ""),
            "decisions": summary.get("decisions", []),
            "action_items": summary.get("action_items", []),
            "topics": summary.get("topics", []),
            "risks": summary.get("risks", []),
            "open_questions": summary.get("open_questions", []),
            "key_quotes": summary.get("key_quotes", []),
            "granola_notes": summary.get("notes", ""),
        }
        if include_transcript:
            if summary.get("transcript"):
                meeting["transcript"] = summary["transcript"]
            else:  # legacy v1 entities: only overlapping chunks are stored
                meeting["transcript_chunks"] = [
                    c.get("text", "") for c in content if c.get("chunk_type") == "raw"
                ]
        return Meeting.model_validate(meeting)

    def get_document(self, spec: SourceSpec, doc_id: str) -> Document | None:
        """One page of a documentation source (Confluence, Notion)."""
        if not self.store.exists(spec):
            return None
        summary, content = self.store.get_entity(spec, doc_id)
        if not summary:
            return None
        doc = {
            "doc_id": doc_id,
            "title": summary.get("title", ""),
            "date": summary.get("date", ""),
            "source_path": summary.get("source_path", ""),
            "headings": summary.get("headings", []),
            "summary": summary.get("text", ""),
            "space": summary.get("space"),
            "content_chunks": [c.get("text", "") for c in content],
            "parent_path": summary.get("parent_path"),
        }
        return Document.model_validate(doc)

    # ── Health ────────────────────────────────────────────────────────────────

    def health_check(self) -> Health:
        qdrant = self.store.health_check()
        ollama = False
        try:
            with httpx.Client(timeout=5) as client:
                client.get(f"{self.embedder.host}/api/tags").raise_for_status()
            ollama = True
        except httpx.HTTPError as e:
            logger.error("Ollama check failed: %s", e)
        return Health(status="ok" if ollama and qdrant else "degraded", ollama=ollama, qdrant=qdrant)
