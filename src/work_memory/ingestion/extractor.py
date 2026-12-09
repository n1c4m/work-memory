"""
LLM Extractor — Extract structured information from meeting transcripts.

Uses LiteLLM for unified access to OpenAI, Anthropic, Mistral and
OpenAI-compatible endpoints (Mammouth).

- Strict JSON-schema structured output when the provider supports it,
  falling back to plain JSON mode otherwise.
- Retries transient failures, then raises ExtractionError: a failed
  extraction must fail the meeting (so it is retried on the next sync)
  instead of storing an empty result forever.
- Results are cached on disk keyed by a hash of the inputs, so re-indexing
  (e.g. after a chunking change) does not re-pay the LLM. The cache entry
  also records the model actually used, token usage and cost.
- Refusals (finish_reason "content_filter", e.g. Claude safety classifiers)
  are retried once on LLM_FALLBACK_MODEL, then raise RefusedExtractionError
  (the note is marked "refused" and not retried until it changes).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import litellm

from work_memory.core.config import LLMSettings, get_settings
from work_memory.ingestion.models import Extraction, ExtractionMeta

logger = logging.getLogger(__name__)

# No "Give Feedback / Get Help" banner on every error; drop parameters a
# given model rejects instead of failing the call.
litellm.suppress_debug_info = True
litellm.drop_params = True

# Bump when the prompt/schema changes to invalidate the extraction cache.
PROMPT_VERSION = "2026-10-v5"
MAX_ATTEMPTS = 3

EXTRACTION_RULES = """Rules:
- Extract only explicitly stated facts. Do not hallucinate.
- Write in the language the meeting was held in.
- "summary": a factual 2-4 sentence recap.
- "participants": only individual people who took part in the meeting (named in
  the title, addressed directly, or clearly speaking). Never "system",
  companies, vendors, products, or job titles alone.
- "people_mentioned": other individuals who are talked about but did not take
  part. A person is never in both lists.
- "decisions": decisions actually made (not proposals).
- "action_items": owner (the person responsible, with their full name when it
  can be determined; "Unknown" only as a last resort), task, due_date
  (YYYY-MM-DD or null).
- "topics": main topics discussed.
- "risks": risks or concerns identified.
- "open_questions": questions raised but not answered.
- "key_quotes": notable verbatim or near-verbatim statements, with speaker
  attribution when available.
- Use [] for any list with no information.
- The transcript is the source of truth for what was said. Granola AI notes,
  when provided, are a summary of the same meeting. When the transcript leaves
  it unclear who said something or who owns a task (e.g. an in-person meeting
  recorded on a single microphone), follow the attribution in the Granola notes.
"""

OWNER_CONTEXT = """Recording context:
- The note owner is {owner}. Transcript lines labelled "Me:" come from the
  owner's microphone. In a remote meeting they are {owner}. In an in-person
  meeting the same microphone also captures the other people in the room, so
  "Me:" lines can be several speakers. Lines labelled "Them:" are remote
  participants heard through the computer audio. Attribute statements and
  tasks from what is said (names, "je vais...", who is addressed), not from
  the label alone.
- Names in the meeting title are participants. In the title, "{first}" without
  another surname is the owner, {owner}.
- Other people share the owner's first name. Someone addressed directly as
  "{first}" during the meeting ("tu vois {first}", "merci {first}") is the
  owner unless the context clearly shows otherwise. A {first} who is only
  talked about in the third person is someone else: use their full name when
  it can be determined, otherwise "{first} (unidentified)".
- Always write the owner as "{owner}", never as "{first}" alone, including as
  the action item owner for everything {owner} commits to or is asked to do.
"""

SYSTEM_PROMPT = (
    "You are an information extraction system specialized in meeting "
    "transcripts. Extract only explicitly stated facts and return JSON "
    "matching the schema."
)

_STR_LIST = {"type": "array", "items": {"type": "string"}}
REQUIRED_KEYS = [
    "summary", "participants", "people_mentioned", "decisions",
    "action_items", "topics", "risks", "open_questions", "key_quotes",
]

EXTRACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": REQUIRED_KEYS,
    "properties": {
        "summary": {"type": "string"},
        "participants": _STR_LIST,
        "people_mentioned": _STR_LIST,
        "decisions": _STR_LIST,
        "action_items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["owner", "task", "due_date"],
                "properties": {
                    "owner": {"type": "string"},
                    "task": {"type": "string"},
                    "due_date": {"type": ["string", "null"]},
                },
            },
        },
        "topics": _STR_LIST,
        "risks": _STR_LIST,
        "open_questions": _STR_LIST,
        "key_quotes": _STR_LIST,
    },
}

# Flipped to False the first time the provider rejects json_schema.
_schema_supported = True


class ExtractionError(RuntimeError):
    pass


class RefusedExtractionError(ExtractionError):
    """The model (and the fallback model) declined to process the content."""


class _Refusal(Exception):
    pass


class FatalExtractionError(ExtractionError):
    """A failure that will hit every note the same way (budget exhausted,
    invalid key, unknown model, unsupported parameter): retrying or moving
    on to the next note is pointless, the sync must stop."""


_FATAL_TYPES = tuple(
    t
    for t in (
        getattr(litellm, "AuthenticationError", None),
        getattr(litellm, "PermissionDeniedError", None),
        getattr(litellm, "NotFoundError", None),
        getattr(litellm, "UnsupportedParamsError", None),
        getattr(litellm, "BudgetExceededError", None),
    )
    if isinstance(t, type)
)
_FATAL_MARKERS = (
    "exceededbudget", "over budget", "budget exceeded", "insufficient_quota",
    "credit balance is too low", "billing", "invalid api key", "invalid x-api-key",
)


def is_fatal(error: Exception) -> bool:
    if _FATAL_TYPES and isinstance(error, _FATAL_TYPES):
        return True
    message = str(error).lower()
    return any(marker in message for marker in _FATAL_MARKERS)


def _build_litellm_model(provider: str, model: str) -> str:
    """
    Return a provider-qualified LiteLLM model identifier.

    Examples:
      provider=anthropic, model=claude-sonnet-5-5 -> anthropic/claude-sonnet-5-5
      provider=mammouth, model=some-model -> openai/some-model (OpenAI-compatible)
      provider=anthropic, model=openai/some-model -> openai/some-model
    """
    provider = (provider or "anthropic").strip().lower()
    model = (model or "").strip()

    # Respect explicit provider-qualified model strings.
    if "/" in model:
        return model

    provider_aliases = {
        "openai": "openai",
        "mammouth": "openai",
        "anthropic": "anthropic",
        "mistral": "mistral",
    }
    normalized = provider_aliases.get(provider, provider)
    return f"{normalized}/{model}"


@dataclass(frozen=True)
class _Target:
    """Where one completion is sent.

    The key travels with each call and is never written to the process
    environment. When it is empty, LiteLLM reads the provider's own variable
    (ANTHROPIC_API_KEY, OPENAI_API_KEY...)."""

    model: str  # provider-qualified LiteLLM id
    api_base: str
    api_key: str


def _primary_target(settings: LLMSettings) -> _Target:
    return _Target(
        model=_build_litellm_model(settings.provider, settings.model),
        api_base=settings.api_base,
        api_key=settings.api_key,
    )


def _fallback_target(primary: _Target, settings: LLMSettings) -> _Target | None:
    """The model retried once after a refusal, or None."""
    model = settings.fallback_model
    if model is None:
        # Default: a Claude primary falls back to Opus (different safety profile).
        model = "anthropic/claude-opus-5-5" if primary.model.startswith("anthropic/") else ""
    if not model:
        return None
    # Endpoint and key belong to the configured provider: a fallback on
    # another provider uses that provider's own environment variable.
    same_provider = model.split("/")[0] == primary.model.split("/")[0]
    return _Target(
        model=model,
        api_base=primary.api_base if same_provider else "",
        api_key=primary.api_key if same_provider else "",
    )


def _truncate(transcript: str, max_chars: int) -> str:
    """Keep the head and the tail (wrap-ups and decisions often come last)."""
    if len(transcript) <= max_chars:
        return transcript
    logger.warning("Transcript truncated from %d to %d chars", len(transcript), max_chars)
    head = int(max_chars * 0.75)
    tail = max_chars - head
    return transcript[:head] + "\n\n[... TRANSCRIPT TRUNCATED ...]\n\n" + transcript[-tail:]


def _build_prompt(
    transcript: str,
    title: str,
    attendees: list[str] | None,
    notes: str,
    date: str = "",
    owner: str = "",
    settings: LLMSettings | None = None,
) -> str:
    settings = settings or get_settings().llm
    owner = (owner or settings.owner_name).strip()
    parts = ["Extract structured data from the meeting below."]
    if owner:
        parts.append(OWNER_CONTEXT.format(owner=owner, first=owner.split()[0]))
    if settings.extra_context:
        parts.append("Additional context from the note owner:\n" + settings.extra_context)
    if date:
        parts.append(
            f"Meeting date: {date[:10]}. Resolve relative deadlines (\"demain\", "
            "\"vendredi\", \"next week\") to YYYY-MM-DD from this date; use null "
            "when no deadline is stated."
        )
    parts.append(EXTRACTION_RULES)
    if title:
        parts.append(f"Meeting title: {title}")
    if attendees:
        parts.append(f"Attendees (from the calendar, often incomplete): {', '.join(attendees)}")
    if notes.strip():
        parts.append("Granola AI notes:\n" + notes.strip()[:15000])
    parts.append("Meeting transcript:\n" + _truncate(transcript, settings.max_input_chars))
    return "\n\n".join(parts)


def _cache_path(cache_dir: Path, meeting_id: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in meeting_id)
    return cache_dir / f"{safe}.json"


def _input_hash(model_str: str, prompt: str) -> str:
    return hashlib.sha256(f"{PROMPT_VERSION}\n{model_str}\n{prompt}".encode()).hexdigest()


def _completion_kwargs(target: _Target, settings: LLMSettings) -> dict:
    kwargs: dict = {"max_tokens": settings.max_tokens}
    if target.api_key:
        kwargs["api_key"] = target.api_key
    if target.api_base:
        kwargs["api_base"] = target.api_base
    # Provider default unless overridden: recent models (GPT-5, Claude 5)
    # reject any temperature other than their default.
    if settings.temperature is not None:
        kwargs["temperature"] = settings.temperature
    # Thinking depth (Claude: output_config.effort; OpenAI: reasoning_effort).
    # "low" measured as good as the default on this task, 2x faster, cheaper.
    effort = settings.reasoning_effort
    if effort and effort != "default":
        kwargs["reasoning_effort"] = effort
    return kwargs


def _meta(response, model_str: str) -> ExtractionMeta:
    usage = getattr(response, "usage", None)
    try:
        cost = round(float(litellm.completion_cost(response)), 6)
    except Exception:  # noqa: BLE001 — LiteLLM raises its own errors for unknown pricing
        cost = None
    return ExtractionMeta(
        model=model_str,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        cost_usd=cost,
        finish_reason=response.choices[0].finish_reason,
    )


def _cached_meta(stored: dict) -> ExtractionMeta:
    """Meta of a cache hit: what the original call recorded, at no cost."""
    known = {f.name for f in fields(ExtractionMeta)}
    values = {k: v for k, v in stored.items() if k in known}
    return ExtractionMeta(**{**values, "cached": True, "cost_usd": 0.0})


def _parse(response) -> dict:
    choice = response.choices[0]
    content = (choice.message.content or "").strip()
    if choice.finish_reason in ("content_filter", "refusal"):
        raise _Refusal(f"model declined the request ({choice.finish_reason})")
    if choice.finish_reason == "length":
        raise ValueError("output truncated (max_tokens reached) — raise LLM_MAX_TOKENS")
    if not content:
        raise ValueError("empty response")
    return json.loads(content)


def _call_llm(target: _Target, prompt: str, settings: LLMSettings) -> tuple[dict, ExtractionMeta]:
    """One completion → (parsed JSON, meta). Raises _Refusal on refusal."""
    global _schema_supported
    kwargs = _completion_kwargs(target, settings)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    if _schema_supported:
        try:
            response = litellm.completion(
                model=target.model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "meeting_extraction",
                        "strict": True,
                        "schema": EXTRACTION_SCHEMA,
                    },
                },
                **kwargs,
            )
            return _parse(response), _meta(response, target.model)
        except litellm.BadRequestError as e:
            if "response_format" not in str(e) and "json_schema" not in str(e):
                raise
            logger.warning("Provider rejected json_schema; falling back to JSON mode")
            _schema_supported = False

    response = litellm.completion(
        model=target.model,
        messages=messages
        + [{"role": "user", "content": "Return JSON with keys: " + ", ".join(REQUIRED_KEYS)}],
        response_format={"type": "json_object"},
        **kwargs,
    )
    return _parse(response), _meta(response, target.model)


def _extract_with(target: _Target, prompt: str, settings: LLMSettings) -> tuple[dict, ExtractionMeta]:
    """Retry transient failures; raise Fatal/_Refusal/ExtractionError."""
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            raw, meta = _call_llm(target, prompt, settings)
            if not isinstance(raw, dict):
                raise ValueError(f"LLM returned {type(raw).__name__}, expected an object")
            return raw, meta
        except _Refusal:
            raise
        except Exception as e:  # retried, then re-raised
            if is_fatal(e):
                raise FatalExtractionError(f"LLM extraction failed (not retryable): {e}") from e
            last_error = e
            logger.warning("Extraction attempt %d/%d failed: %s", attempt, MAX_ATTEMPTS, e)
            if attempt < MAX_ATTEMPTS:
                time.sleep(2**attempt)
    raise ExtractionError(f"LLM extraction failed: {last_error}")


def extract_structure(
    transcript: str,
    title: str = "",
    attendees: list[str] | None = None,
    notes: str = "",
    meeting_id: str | None = None,
    use_cache: bool = True,
    date: str = "",
    owner: str = "",
    settings: LLMSettings | None = None,
) -> tuple[Extraction, ExtractionMeta]:
    """
    Extract structured meeting information using an LLM.

    Returns the validated extraction and the call's meta (model, tokens,
    cost, whether it came from the cache).
    Raises FatalExtractionError (stop the sync), RefusedExtractionError, or
    ExtractionError (retry next sync).
    """
    settings = settings or get_settings().llm
    target = _primary_target(settings)
    prompt = _build_prompt(transcript, title, attendees, notes, date=date, owner=owner, settings=settings)
    input_hash = _input_hash(target.model, prompt)

    cache_file = _cache_path(settings.cache_dir, meeting_id) if meeting_id else None
    if use_cache and cache_file and cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text())
            if cached.get("input_hash") == input_hash:
                logger.info("Extraction cache hit")
                extraction = Extraction.from_llm(cached["raw"], attendees)
                return extraction, _cached_meta(cached.get("meta", {}))
        except (OSError, ValueError, KeyError, TypeError) as e:  # corrupt cache entry: recompute
            logger.warning("Ignoring unreadable extraction cache %s: %s", cache_file, e)

    logger.info("Extracting structure using %s...", target.model)
    try:
        raw, meta = _extract_with(target, prompt, settings)
    except _Refusal as refusal:
        fallback = _fallback_target(target, settings)
        if fallback is None:
            raise RefusedExtractionError(f"{target.model}: {refusal}") from refusal
        logger.warning("%s declined (%s); retrying with %s", target.model, refusal, fallback.model)
        try:
            raw, meta = _extract_with(fallback, prompt, settings)
        except _Refusal as second:
            raise RefusedExtractionError(f"{target.model} and {fallback.model}: {second}") from second

    extraction = Extraction.from_llm(raw, attendees)
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "input_hash": input_hash,
                    "prompt_version": PROMPT_VERSION,
                    "model": target.model,
                    "meta": asdict(meta),
                    "raw": raw,
                },
                ensure_ascii=False,
                indent=1,
            )
        )

    logger.info(
        "Extracted with %s: %d decisions, %d action items, %d topics "
        "(%s in / %s out tokens, $%s)",
        meta.model, len(extraction.decisions), len(extraction.action_items),
        len(extraction.topics), meta.input_tokens, meta.output_tokens, meta.cost_usd,
    )
    return extraction, meta
