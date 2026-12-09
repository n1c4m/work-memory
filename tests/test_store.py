import pytest

from work_memory.core.sources import CONFLUENCE, MEETINGS
from work_memory.core.sparse import encode_document, encode_query
from work_memory.core.store import InvalidDateError, PointData, date_filter, point_id


def _meeting_points(embedder, mid, date, n_chunks, words="", source="granola"):
    texts = ["summary " + words] + [f"chunk {i} {words}" for i in range(n_chunks)]
    vecs = embedder.embed_documents(texts)
    pts = []
    for i, (t, v) in enumerate(zip(texts, vecs, strict=True)):
        ctype = "summary" if i == 0 else "raw"
        key = "summary" if i == 0 else f"raw:{i - 1}"
        payload = {"chunk_type": ctype, "text": t, "title": mid, "date": date, "source": source}
        if i:
            payload["chunk_index"] = i - 1
        else:
            payload["transcript"] = "full transcript"
        pts.append(PointData(key=key, dense=v, sparse=encode_document(t), payload=payload))
    return pts


def test_ensure_creates_v2_once(memory_store, fake_embedder):
    assert memory_store.ensure_collection(MEETINGS, 8) is True
    assert memory_store.ensure_collection(MEETINGS, 8) is False
    assert memory_store.schema_version(MEETINGS) == "v2"


def test_replace_entity_removes_stale_points(memory_store, fake_embedder):
    memory_store.ensure_collection(MEETINGS, 8)
    memory_store.replace_entity(MEETINGS, "m1", _meeting_points(fake_embedder, "m1", "2026-10-01T00:00:00Z", 10))
    memory_store.replace_entity(MEETINGS, "m1", _meeting_points(fake_embedder, "m1", "2026-10-01T00:00:00Z", 3))
    summary, content = memory_store.get_entity(MEETINGS, "m1")
    assert summary["meeting_id"] == "m1"
    assert [c["chunk_index"] for c in content] == [0, 1, 2]


def test_get_entity_paginates_past_one_page(memory_store, fake_embedder):
    memory_store.ensure_collection(MEETINGS, 8)
    memory_store.replace_entity(MEETINGS, "big", _meeting_points(fake_embedder, "big", "2026-10-01T00:00:00Z", 400))
    _, content = memory_store.get_entity(MEETINGS, "big")
    assert len(content) == 400


def test_list_is_most_recent_first_with_date_filter(memory_store, fake_embedder):
    memory_store.ensure_collection(MEETINGS, 8)
    for i, date in enumerate(["2026-03-01T09:00:00Z", "2026-10-13T08:00:00Z", "2026-06-01T10:00:00Z"]):
        memory_store.replace_entity(MEETINGS, f"m{i}", _meeting_points(fake_embedder, f"m{i}", date, 1))
    listed = memory_store.list_entities(MEETINGS, limit=2)
    assert [m["meeting_id"] for m in listed] == ["m1", "m2"]
    assert "transcript" not in listed[0]
    ranged = memory_store.list_entities(MEETINGS, limit=10, date_from="2026-05-01", date_to="2026-10-13")
    assert {m["meeting_id"] for m in ranged} == {"m1", "m2"}  # date_to is inclusive


def test_hybrid_search_finds_keyword_match(memory_store, fake_embedder):
    memory_store.ensure_collection(MEETINGS, 8)
    memory_store.replace_entity(MEETINGS, "a", _meeting_points(fake_embedder, "a", "2026-10-01T00:00:00Z", 2, "atlas marc"))
    memory_store.replace_entity(MEETINGS, "b", _meeting_points(fake_embedder, "b", "2026-10-01T00:00:00Z", 2, "budget review"))
    hits = memory_store.hybrid_search(
        MEETINGS, fake_embedder.embed_query("atlas"), encode_query("atlas"), limit=3
    )
    assert hits[0].payload["meeting_id"] == "a"
    assert all("transcript" not in h.payload for h in hits)


def test_entity_ids_by_source_and_delete(memory_store, fake_embedder):
    memory_store.ensure_collection(MEETINGS, 8)
    memory_store.replace_entity(MEETINGS, "g", _meeting_points(fake_embedder, "g", "2026-10-01T00:00:00Z", 1))
    memory_store.replace_entity(MEETINGS, "f", _meeting_points(fake_embedder, "f", "2026-10-01T00:00:00Z", 1, source="file"))
    assert memory_store.entity_ids(MEETINGS, source="granola") == {"g"}
    memory_store.delete_entity(MEETINGS, "g")
    assert memory_store.entity_ids(MEETINGS) == {"f"}


def test_legacy_v1_collection_is_readable_but_not_writable(memory_store, fake_embedder):
    import pytest
    from qdrant_client import models as qm

    from work_memory.core.store import LegacySchemaError

    name = memory_store.collection(MEETINGS)
    memory_store.client.create_collection(name, vectors_config=qm.VectorParams(size=8, distance=qm.Distance.COSINE))
    memory_store.client.upsert(name, [qm.PointStruct(id=point_id("old", "summary"), vector=fake_embedder.embed_query("x"),
                                                     payload={"meeting_id": "old", "chunk_type": "summary", "text": "x"})])
    assert memory_store.schema_version(MEETINGS) == "v1"
    hits = memory_store.hybrid_search(MEETINGS, fake_embedder.embed_query("x"), encode_query("x"), limit=1)
    assert hits[0].payload["meeting_id"] == "old"
    with pytest.raises(LegacySchemaError):
        memory_store.ensure_collection(MEETINGS, 8)


def test_date_filter_bounds():
    cond = date_filter("2026-03-01", "2026-03-18")
    assert cond.range.gte.day == 1
    assert cond.range.lt.day == 19  # inclusive end date
    assert date_filter(None, None) is None


@pytest.mark.parametrize("name", ["date_from", "date_to"])
def test_invalid_date_names_the_parameter_and_the_expected_format(name):
    with pytest.raises(InvalidDateError, match=f"{name} must be an ISO date .* got 'last week'"):
        date_filter(**{"date_from": None, "date_to": None, name: "last week"})


def test_date_bounds_accept_datetimes_and_blank_values():
    assert date_filter("  ", "") is None
    cond = date_filter("2026-03-01T09:00:00Z", "2026-03-18T18:00:00+01:00")
    assert cond.range.gte.hour == 9
    assert cond.range.lt.day == 18  # a datetime end bound is used as is


def test_only_sources_with_spaces_get_a_space_index(memory_store, fake_embedder, monkeypatch):
    created = set()
    create = memory_store.client.create_payload_index

    def record(name, field_name, field_schema):
        created.add((name, field_name))
        return create(name, field_name=field_name, field_schema=field_schema)

    monkeypatch.setattr(memory_store.client, "create_payload_index", record)
    for spec in (MEETINGS, CONFLUENCE):
        memory_store.ensure_collection(spec, fake_embedder.vector_size())
        memory_store.ensure_indexes(spec)

    assert (memory_store.collection(CONFLUENCE), "space") in created
    assert (memory_store.collection(MEETINGS), "date") in created
    assert (memory_store.collection(MEETINGS), "space") not in created
