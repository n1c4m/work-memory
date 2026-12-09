from work_memory.ingestion.granola import MAX_TURN_CHARS, GranolaClient


def _seg(text, source="microphone", t="2026-10-13T08:00:00Z", label=None):
    speaker = {"source": source}
    if label:
        speaker["diarization_label"] = label
    return {"text": text, "start_time": t, "speaker": speaker}


def client():
    return GranolaClient(api_key="grn_test")


def test_consecutive_segments_are_merged_into_turns():
    segs = [
        _seg("Bonjour.", t="2026-10-13T08:00:00Z"),
        _seg("Ça va ?", t="2026-10-13T08:00:02Z"),
        _seg("Oui merci.", source="speaker", t="2026-10-13T08:00:05Z"),
        _seg("On commence.", t="2026-10-13T08:01:10Z"),
    ]
    out = client()._format_transcript(segs).splitlines()
    assert out == [
        "Me: [00:00] Bonjour. Ça va ?",
        "Them: [00:05] Oui merci.",
        "Me: [01:10] On commence.",
    ]


def test_single_speaker_meeting_is_capped_per_line():
    segs = [_seg("x" * 100) for _ in range(50)]
    lines = client()._format_transcript(segs).splitlines()
    assert len(lines) > 5
    assert all(len(line) <= MAX_TURN_CHARS + 30 for line in lines)


def test_diarization_label_wins():
    out = client()._format_transcript([_seg("Hi", label="Speaker A")])
    assert out.startswith("Speaker A: ")


def test_normalize_note_keeps_notes_and_metadata():
    note = {
        "id": "not_1",
        "title": "  ",
        "created_at": "2026-10-13T08:00:00Z",
        "updated_at": "2026-10-14T08:00:00Z",
        "deleted_at": None,
        "web_url": "https://notes.granola.ai/d/x",
        "attendees": [{"name": "Jane"}, {"email": "b@x.com"}, {"name": "jane"}],
        "summary_markdown": "### Décisions\n- Go",
        "private_notes_markdown": "penser à relancer",
        "transcript": [_seg("Hello")],
    }
    doc = client()._normalize_note(note)
    assert doc.title == "Untitled Meeting"
    assert doc.date == "2026-10-13T08:00:00Z"
    assert doc.attendees == ["Jane", "b@x.com"]
    assert "### Décisions" in doc.notes and "## My notes" in doc.notes
    assert doc.web_url.startswith("https://")
    assert doc.transcript == "Me: [00:00] Hello"


def test_calendar_event_start_is_preferred():
    note = {"created_at": "2026-10-13T08:05:00Z", "calendar_event": {"start_time": "2026-10-13T08:00:00Z"}}
    assert client()._normalize_note(note).date == "2026-10-13T08:00:00Z"
