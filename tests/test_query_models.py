import pytest

from work_memory.core import SOURCES
from work_memory.query.models import HIT_MODELS, SUMMARY_MODELS, Meeting, MeetingHit


@pytest.mark.parametrize("key", sorted(SOURCES))
def test_every_field_a_source_serves_is_in_its_models(key):
    """A payload key added to a SourceSpec but not to the model would be
    dropped silently: fail here instead."""
    spec = SOURCES[key]
    hit_fields = set(HIT_MODELS[key].model_fields)
    assert {spec.id_field, *spec.summary_hit_fields, *spec.content_hit_fields} <= hit_fields
    served = {f.validation_alias or name for name, f in SUMMARY_MODELS[key].model_fields.items()}
    assert set(spec.list_fields) <= served


def test_points_written_with_the_first_schema_are_still_readable():
    legacy_item = {"owner": "", "task": "Send the spec", "deadline": "2026-10-20", "due_date": "2026-10-20"}
    hit = MeetingHit.model_validate(
        {"source": "meetings", "meeting_id": "m1", "chunk_type": "summary", "text": "t", "retrieval_score": 0.1,
         "action_items": [legacy_item], "key_topics": ["API"]}
    )
    assert hit.public()["action_items"] == [
        {"owner": "Unknown", "task": "Send the spec", "due_date": "2026-10-20"}
    ]
    assert "key_topics" not in hit.public()
    assert Meeting.model_validate({"meeting_id": "m1", "action_items": [legacy_item]}).action_items[0].due_date
