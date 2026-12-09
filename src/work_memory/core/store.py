"""
Qdrant store shared by ingestion (writes) and query (reads).

Collection schema (v2):
  vectors:        "dense"  — Ollama embedding, cosine
  sparse vectors: "bm25"   — core.sparse, IDF modifier (server-side IDF)
  payload indexes: <id_field>, chunk_type, source (keyword), date (datetime)

Each entity (meeting / doc) = one `summary` point + N content points that
share the same id field. Point ids are deterministic (uuid5) so re-ingesting
overwrites in place; stale points are removed *after* the upsert, so an
entity is never missing from the index while it is being replaced.

Read paths stay compatible with v1 collections (single unnamed dense vector,
no sparse) so the query service keeps working until data is re-ingested.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from work_memory.core.config import Settings, get_settings
from work_memory.core.sources import SourceSpec

logger = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "bm25"
UPSERT_BATCH = 64
SCROLL_PAGE = 256

# Heavy payload keys never returned in search hits / listings.
HEAVY_FIELDS = ["transcript", "notes"]


class LegacySchemaError(RuntimeError):
    """Raised when writing to a v1 collection (unnamed vector, no sparse)."""


class InvalidDateError(ValueError):
    """A date bound supplied by a caller is not an ISO date or datetime.

    The message is written for the caller (an HTTP client or an LLM using a
    tool): it names the parameter and shows the expected format."""


@dataclass
class PointData:
    key: str  # unique within the entity, e.g. "summary", "raw:3", "notes:0"
    dense: list[float]
    sparse: tuple[list[int], list[float]]
    payload: dict = field(default_factory=dict)


def point_id(entity_id: str, key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{entity_id}:{key}"))


def _parse_bound(value: str | None, name: str, end: bool) -> datetime | None:
    """Parse an ISO date/datetime bound. A date-only `end` bound is inclusive
    of the whole day (converted to < next midnight). A bound without a UTC
    offset is read as UTC, like the stored dates."""
    value = (value or "").strip()
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        raise InvalidDateError(
            f"{name} must be an ISO date (2026-03-01) or datetime "
            f"(2026-03-01T09:00:00Z), got {value!r}"
        ) from None
    if end and len(value) <= 10:
        dt = dt + timedelta(days=1)
    return dt


def space_filter(space: str) -> qm.FieldCondition:
    return qm.FieldCondition(key="space", match=qm.MatchValue(value=space))


def date_filter(date_from: str | None, date_to: str | None) -> qm.FieldCondition | None:
    """Qdrant condition for `date_from <= date <= date_to` (both optional).
    Raises InvalidDateError on a bound that is not ISO."""
    gte = _parse_bound(date_from, "date_from", end=False)
    lt = _parse_bound(date_to, "date_to", end=True)
    if not gte and not lt:
        return None
    return qm.FieldCondition(key="date", range=qm.DatetimeRange(gte=gte, lt=lt))


class VectorStore:
    def __init__(self, settings: Settings | None = None, client: QdrantClient | None = None):
        self.settings = settings or get_settings()
        self.client = client or QdrantClient(
            host=self.settings.qdrant_host, port=self.settings.qdrant_port
        )
        self._schema_cache: dict[str, str] = {}

    # ── Schema ────────────────────────────────────────────────────────────────

    def collection(self, spec: SourceSpec) -> str:
        return spec.collection(self.settings)

    def exists(self, spec: SourceSpec) -> bool:
        """False until something has been ingested into this source."""
        return self.schema_version(spec) != "missing"

    def schema_version(self, spec: SourceSpec) -> str:
        """'v2' (named dense + sparse), 'v1' (legacy unnamed vector) or 'missing'."""
        name = self.collection(spec)
        if name in self._schema_cache:
            return self._schema_cache[name]
        if not self.client.collection_exists(name):
            return "missing"
        vectors = self.client.get_collection(name).config.params.vectors
        version = "v2" if isinstance(vectors, dict) and DENSE in vectors else "v1"
        self._schema_cache[name] = version
        return version

    def ensure_collection(self, spec: SourceSpec, vector_size: int) -> bool:
        """Create the v2 collection if missing. Returns True if it was created.

        Raises LegacySchemaError if a v1 collection exists (it must be dropped
        and re-ingested, see `drop-collections`)."""
        name = self.collection(spec)
        version = self.schema_version(spec)
        if version == "v1":
            raise LegacySchemaError(
                f"Collection '{name}' uses the legacy v1 schema (no named vectors, "
                "no BM25). Drop it with `drop-collections --yes --only "
                f"{spec.key}` and re-ingest."
            )
        created = False
        if version == "missing":
            self.client.create_collection(
                collection_name=name,
                vectors_config={
                    DENSE: qm.VectorParams(size=vector_size, distance=qm.Distance.COSINE)
                },
                sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
            )
            self._schema_cache[name] = "v2"
            created = True
            logger.info("Created collection '%s' (dense=%d + bm25)", name, vector_size)
        else:
            vectors = self.client.get_collection(name).config.params.vectors
            assert isinstance(vectors, dict)  # v2 schema: named vectors (checked above)
            existing = vectors[DENSE].size
            if int(existing) != int(vector_size):
                raise ValueError(
                    f"Collection '{name}' dense size {existing} != embedder size "
                    f"{vector_size}. Drop and re-ingest."
                )
        self.ensure_indexes(spec)
        return created

    def ensure_indexes(self, spec: SourceSpec) -> None:
        """Idempotently create payload indexes (also safe on v1 collections)."""
        name = self.collection(spec)
        if not self.client.collection_exists(name):
            return
        wanted = {
            spec.id_field: qm.PayloadSchemaType.KEYWORD,
            "chunk_type": qm.PayloadSchemaType.KEYWORD,
            "source": qm.PayloadSchemaType.KEYWORD,
            "date": qm.PayloadSchemaType.DATETIME,
        }
        if "space" in spec.list_fields:  # exported pages have a space, meetings do not
            wanted["space"] = qm.PayloadSchemaType.KEYWORD
        existing = self.client.get_collection(name).payload_schema or {}
        for key, schema in wanted.items():
            if key in existing:
                continue
            try:
                self.client.create_payload_index(name, field_name=key, field_schema=schema)
                logger.info("Created payload index %s.%s (%s)", name, key, schema.value)
            except Exception as e:  # noqa: BLE001 — an index is an optimisation: never block on it
                logger.warning("Could not create index %s.%s: %s", name, key, e)

    def drop_collection(self, spec: SourceSpec) -> bool:
        name = self.collection(spec)
        self._schema_cache.pop(name, None)
        if self.client.collection_exists(name):
            self.client.delete_collection(name)
            logger.info("Dropped collection '%s'", name)
            return True
        return False

    # ── Writes ────────────────────────────────────────────────────────────────

    def replace_entity(self, spec: SourceSpec, entity_id: str, points: list[PointData]) -> None:
        """Upsert all points of an entity, then delete its stale points."""
        name = self.collection(spec)
        structs = []
        for p in points:
            payload = dict(p.payload)
            payload[spec.id_field] = entity_id
            indices, values = p.sparse
            structs.append(
                qm.PointStruct(
                    id=point_id(entity_id, p.key),
                    vector={
                        DENSE: p.dense,
                        SPARSE: qm.SparseVector(indices=indices, values=values),
                    },
                    payload=payload,
                )
            )
        for start in range(0, len(structs), UPSERT_BATCH):
            self.client.upsert(name, points=structs[start : start + UPSERT_BATCH], wait=True)

        keep_ids = [s.id for s in structs]
        self.client.delete(
            name,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(key=spec.id_field, match=qm.MatchValue(value=entity_id))],
                    must_not=[qm.HasIdCondition(has_id=keep_ids)],
                )
            ),
            wait=True,
        )

    def delete_entity(self, spec: SourceSpec, entity_id: str) -> None:
        self.client.delete(
            self.collection(spec),
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(key=spec.id_field, match=qm.MatchValue(value=entity_id))]
                )
            ),
            wait=True,
        )

    # ── Reads ─────────────────────────────────────────────────────────────────

    def _scroll_all(self, name: str, scroll_filter: qm.Filter, with_payload) -> list:
        points, offset = [], None
        while True:
            batch, offset = self.client.scroll(
                name,
                scroll_filter=scroll_filter,
                limit=SCROLL_PAGE,
                offset=offset,
                with_payload=with_payload,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None:
                return points

    def entity_ids(self, spec: SourceSpec, source: str | None = None) -> set[str]:
        """All entity ids (from summary points), optionally for one `source`."""
        name = self.collection(spec)
        if not self.client.collection_exists(name):
            return set()
        must: list[qm.Condition] = [
            qm.FieldCondition(key="chunk_type", match=qm.MatchValue(value="summary"))
        ]
        if source:
            must.append(qm.FieldCondition(key="source", match=qm.MatchValue(value=source)))
        points = self._scroll_all(name, qm.Filter(must=must), [spec.id_field])
        return {p.payload.get(spec.id_field) for p in points if p.payload}

    def list_entities(
        self,
        spec: SourceSpec,
        limit: int = 20,
        date_from: str | None = None,
        date_to: str | None = None,
        space: str | None = None,
    ) -> list[dict]:
        """Most recent entities first (summary points ordered by `date`)."""
        name = self.collection(spec)
        must: list[qm.Condition] = [
            qm.FieldCondition(key="chunk_type", match=qm.MatchValue(value="summary"))
        ]
        if (cond := date_filter(date_from, date_to)) is not None:
            must.append(cond)
        if space is not None:
            must.append(space_filter(space))
        flt = qm.Filter(must=must)
        try:
            points, _ = self.client.scroll(
                name,
                scroll_filter=flt,
                limit=limit,
                order_by=qm.OrderBy(key="date", direction=qm.Direction.DESC),
                with_payload=list(spec.list_fields) + ["text"],
                with_vectors=False,
            )
        except Exception as e:  # noqa: BLE001 — e.g. missing datetime index
            logger.warning("order_by on date failed (%s); sorting client-side", e)
            points = self._scroll_all(name, flt, list(spec.list_fields) + ["text"])
            points.sort(key=lambda p: (p.payload or {}).get("date", ""), reverse=True)
            points = points[:limit]

        out = []
        for p in points:
            payload = p.payload or {}
            item = {k: payload.get(k) for k in spec.list_fields if k in payload}
            item.setdefault("summary", (payload.get("text") or "")[:300])
            out.append(item)
        return out

    def spaces(self, spec: SourceSpec) -> dict[str, int]:
        """The spaces of a source and how many pages each holds."""
        name = self.collection(spec)
        summaries = qm.Filter(
            must=[qm.FieldCondition(key="chunk_type", match=qm.MatchValue(value="summary"))]
        )
        try:
            response = self.client.facet(name, key="space", facet_filter=summaries, limit=1000, exact=True)
            return {str(hit.value): hit.count for hit in response.hits}
        except Exception as e:  # noqa: BLE001 — e.g. no keyword index yet: count by reading
            logger.warning("Facet on space failed (%s); counting client-side", e)
            counts: dict[str, int] = {}
            for point in self._scroll_all(name, summaries, ["space"]):
                if space := (point.payload or {}).get("space"):
                    counts[space] = counts.get(space, 0) + 1
            return counts

    def get_entity(self, spec: SourceSpec, entity_id: str) -> tuple[dict | None, list[dict]]:
        """Return (summary_payload, content_payloads sorted by chunk_type/index)."""
        flt = qm.Filter(
            must=[qm.FieldCondition(key=spec.id_field, match=qm.MatchValue(value=entity_id))]
        )
        points = self._scroll_all(self.collection(spec), flt, True)
        summary, content = None, []
        for p in points:
            payload = p.payload or {}
            if payload.get("chunk_type") == "summary":
                summary = payload
            else:
                content.append(payload)
        content.sort(key=lambda c: (c.get("chunk_type", ""), c.get("chunk_index", 0)))
        return summary, content

    def hybrid_search(
        self,
        spec: SourceSpec,
        dense: list[float],
        sparse: tuple[list[int], list[float]],
        limit: int,
        query_filter: qm.Filter | None = None,
    ) -> list[qm.ScoredPoint]:
        """Dense + BM25 fused with RRF (v2), or dense-only on v1 collections."""
        name = self.collection(spec)
        payload_selector = qm.PayloadSelectorExclude(exclude=HEAVY_FIELDS)
        if self.schema_version(spec) != "v2":
            response = self.client.query_points(
                name, query=dense, limit=limit, query_filter=query_filter,
                with_payload=payload_selector,
            )
            return response.points

        indices, values = sparse
        prefetch = [qm.Prefetch(query=dense, using=DENSE, limit=limit * 2, filter=query_filter)]
        if indices:
            prefetch.append(
                qm.Prefetch(
                    query=qm.SparseVector(indices=indices, values=values),
                    using=SPARSE,
                    limit=limit * 2,
                    filter=query_filter,
                )
            )
        response = self.client.query_points(
            name,
            prefetch=prefetch,
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            limit=limit,
            query_filter=query_filter,
            with_payload=payload_selector,
        )
        return response.points

    def health_check(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception as e:  # noqa: BLE001 — any failure means "not healthy"
            logger.error("Qdrant health check failed: %s", e)
            return False
