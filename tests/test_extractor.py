import dataclasses
import json
import os

import pytest

from work_memory.ingestion import extractor
from work_memory.ingestion.models import Extraction, ExtractionMeta


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("EXTRACTION_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-5.4-mini")
    monkeypatch.setattr(extractor.time, "sleep", lambda s: None)


META = ExtractionMeta(model="m", input_tokens=10, output_tokens=5, cost_usd=0.01, finish_reason="stop")

RAW = {
    "summary": "On a validé le scope.",
    "participants": ["Lucie", " "],
    "people_mentioned": ["Marc", "lucie"],
    "decisions": ["Séparer la FAQ"],
    "action_items": [{"owner": "", "task": "Envoyer le spec", "due_date": None}, {"task": ""}],
    "topics": ["API"],
    "risks": [],
    "open_questions": [],
    "key_quotes": [],
}


def test_llm_output_is_validated_and_normalized():
    result = Extraction.from_llm(RAW, ["Jane"])
    assert result.participants == ["Lucie"]  # blank entries dropped
    assert result.model_dump()["action_items"] == [
        {"owner": "Unknown", "task": "Envoyer le spec", "due_date": None}  # the item without a task is dropped
    ]
    assert result.people_mentioned == ["Marc"]  # never also a participant


def test_llm_output_of_the_wrong_shape_does_not_crash():
    result = Extraction.from_llm(
        {"summary": None, "decisions": "not a list", "action_items": ["x", {"task": " Ship ", "deadline": "2026-10-20"}],
         "key_topics": ["API"], "unexpected": 1},
        ["Jane", ""],
    )
    assert result.decisions == []
    assert result.model_dump()["action_items"] == [{"owner": "Unknown", "task": "Ship", "due_date": "2026-10-20"}]
    assert result.topics == ["API"]  # key of the first schema is still read
    assert result.participants == ["Jane"]  # falls back to the calendar attendees
    assert result.summary == "Topics: API"  # never empty: it is what gets embedded


def test_wire_schema_matches_the_model():
    assert set(extractor.EXTRACTION_SCHEMA["required"]) == set(Extraction.model_fields)
    item = extractor.EXTRACTION_SCHEMA["properties"]["action_items"]["items"]
    assert set(item["required"]) == {"owner", "task", "due_date"}


def test_cache_hit_skips_llm(monkeypatch):
    calls = []
    monkeypatch.setattr(extractor, "_call_llm", lambda *a: calls.append(1) or (RAW, META))
    first = extractor.extract_structure("Me: hello", title="T", meeting_id="not_1")
    second = extractor.extract_structure("Me: hello", title="T", meeting_id="not_1")
    assert len(calls) == 1
    (first, first_meta), (second, second_meta) = first, second
    assert first_meta.cached is False
    assert second_meta == dataclasses.replace(META, cached=True, cost_usd=0.0)
    assert first == second
    # Changed input → cache miss.
    extractor.extract_structure("Me: hello again", title="T", meeting_id="not_1")
    assert len(calls) == 2
    # Explicit refresh bypasses the cache.
    extractor.extract_structure("Me: hello again", title="T", meeting_id="not_1", use_cache=False)
    assert len(calls) == 3


def test_retries_then_raises(monkeypatch):
    calls = []

    def boom(*a):
        calls.append(1)
        raise json.JSONDecodeError("bad", "", 0)

    monkeypatch.setattr(extractor, "_call_llm", boom)
    with pytest.raises(extractor.ExtractionError):
        extractor.extract_structure("Me: hello", meeting_id="not_2")
    assert len(calls) == extractor.MAX_ATTEMPTS


def test_transient_failure_recovers(monkeypatch):
    outcomes = iter([RuntimeError("429"), (RAW, META)])

    def flaky(*a):
        o = next(outcomes)
        if isinstance(o, Exception):
            raise o
        return o

    monkeypatch.setattr(extractor, "_call_llm", flaky)
    extraction, _ = extractor.extract_structure("Me: hi")
    assert extraction.decisions == ["Séparer la FAQ"]


def test_truncate_keeps_head_and_tail():
    text = "HEAD" + "x" * 1000 + "TAIL"
    out = extractor._truncate(text, 200)
    assert out.startswith("HEAD") and out.endswith("TAIL") and "TRUNCATED" in out


def test_prompt_includes_notes_date_owner_and_context(monkeypatch):
    monkeypatch.setenv("EXTRACTION_MAX_CHARS", "1000")
    monkeypatch.setenv("EXTRACTION_CONTEXT", "Le manager s'appelle aussi Jane.")
    prompt = extractor._build_prompt(
        "Me: hi", "Sync", ["A"], "### Notes Granola",
        date="2026-10-13T08:37:15Z", owner="Jane Doe",
    )
    assert "Granola AI notes" in prompt and "Meeting title: Sync" in prompt
    assert "Meeting date: 2026-10-13." in prompt
    assert 'never as "Jane" alone' in prompt
    assert "in-person" in prompt  # "Me:" can be several speakers
    assert "Le manager s'appelle aussi Jane." in prompt


def test_prompt_without_owner_has_no_owner_rules(monkeypatch):
    monkeypatch.delenv("NOTE_OWNER_NAME", raising=False)
    assert "Recording context" not in extractor._build_prompt("Me: hi", "T", [], "")


def test_refusal_falls_back_once(monkeypatch):
    models = []

    def fake(target, prompt, settings):
        models.append(target.model)
        if target.model == "anthropic/claude-sonnet-5-5":
            raise extractor._Refusal("declined")
        return RAW, dataclasses.replace(META, model=target.model)

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)
    monkeypatch.setattr(extractor, "_call_llm", fake)
    _, meta = extractor.extract_structure("Me: hi")
    assert models == ["anthropic/claude-sonnet-5-5", "anthropic/claude-opus-5-5"]
    assert meta.model == "anthropic/claude-opus-5-5"


def test_double_refusal_raises_refused(monkeypatch):
    def always_refuse(*a):
        raise extractor._Refusal("declined")

    monkeypatch.setenv("LLM_FALLBACK_MODEL", "openai/other")
    monkeypatch.setattr(extractor, "_call_llm", always_refuse)
    with pytest.raises(extractor.RefusedExtractionError):
        extractor.extract_structure("Me: hi")


def test_parse_detects_refusal_and_truncation():
    def resp(finish, content="{}"):
        msg = type("M", (), {"content": content})()
        return type("R", (), {"choices": [type("C", (), {"finish_reason": finish, "message": msg})()]})()

    with pytest.raises(extractor._Refusal):
        extractor._parse(resp("content_filter", ""))
    with pytest.raises(ValueError, match="max_tokens"):
        extractor._parse(resp("length", '{"a"'))
    assert extractor._parse(resp("stop", '{"a": 1}')) == {"a": 1}


def test_budget_error_is_fatal_and_not_retried(monkeypatch):
    calls = []

    def over_budget(*a):
        calls.append(1)
        raise RuntimeError("OpenAIException - ExceededBudget: User=1 over budget. Spend=2.0, Budget=2.0")

    monkeypatch.setattr(extractor, "_call_llm", over_budget)
    with pytest.raises(extractor.FatalExtractionError):
        extractor.extract_structure("Me: hello", meeting_id="not_3")
    assert len(calls) == 1


def test_no_temperature_sent_by_default(monkeypatch):
    seen = {}

    class Resp:
        choices = [type("C", (), {"finish_reason": "stop", "message": type("M", (), {"content": json.dumps(RAW)})()})()]
        usage = None

    def fake_completion(**kw):
        seen.update(kw)
        return Resp()

    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)
    monkeypatch.setattr(extractor.litellm, "completion", fake_completion)
    extractor.extract_structure("Me: hi")
    assert "temperature" not in seen
    assert seen["response_format"]["type"] == "json_schema"
    assert seen["max_tokens"] == 16000
    assert seen["reasoning_effort"] == "low"


def _completion_recorder(monkeypatch):
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        message = type("M", (), {"content": json.dumps(RAW)})()
        choice = type("C", (), {"finish_reason": "stop", "message": message})()
        return type("R", (), {"choices": [choice], "usage": None})()

    monkeypatch.setattr(extractor.litellm, "completion", completion)
    return calls


def test_api_key_is_passed_per_call_and_environment_is_left_alone(monkeypatch):
    calls = _completion_recorder(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("LLM_API_KEY", "configured-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ambient-key")

    extractor.extract_structure("Me: hi")

    assert calls[0]["api_key"] == "configured-key"
    assert os.environ["ANTHROPIC_API_KEY"] == "ambient-key"


def test_without_llm_api_key_the_provider_variable_is_used(monkeypatch):
    calls = _completion_recorder(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ambient-key")

    extractor.extract_structure("Me: hi")

    assert "api_key" not in calls[0]  # LiteLLM reads ANTHROPIC_API_KEY itself
    assert os.environ["ANTHROPIC_API_KEY"] == "ambient-key"


def test_fallback_on_another_provider_does_not_get_the_configured_key(monkeypatch):
    seen = []

    def fake(target, prompt, settings):
        seen.append((target.model, target.api_key))
        if target.model.startswith("anthropic/"):
            raise extractor._Refusal("declined")
        return RAW, dataclasses.replace(META, model=target.model)

    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-sonnet-5-5")
    monkeypatch.setenv("LLM_API_KEY", "anthropic-key")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "openai/other")
    monkeypatch.setattr(extractor, "_call_llm", fake)

    extractor.extract_structure("Me: hi")

    assert seen == [("anthropic/claude-sonnet-5-5", "anthropic-key"), ("openai/other", "")]
