"""
Typed objects of the ingestion pipeline.

Plain dataclasses carry data between our own modules (`MeetingNote`, `Page`,
`ExtractionMeta`). `Extraction` is a Pydantic model because it is a boundary:
it is what an LLM returned, and it is validated and normalized before
anything is stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from work_memory.core.models import ActionItem


@dataclass(frozen=True)
class MeetingNote:
    """A meeting ready to ingest, whatever it came from (Granola, a file)."""

    id: str
    title: str
    date: str  # ISO start of the meeting
    transcript: str = ""
    notes: str = ""  # Granola AI summary + private notes (markdown)
    attendees: list[str] = field(default_factory=list)
    owner: str = ""  # who "Me:" is in the transcript
    web_url: str = ""
    updated_at: str = ""
    deleted_at: str | None = None


@dataclass(frozen=True)
class Page:
    """One page of an HTML export (Confluence, Notion)."""

    id: str
    title: str
    content: str
    space: str  # name of the export folder: one Confluence space, one Notion workspace
    source_path: str  # path relative to the export folder
    parent_path: str
    headings: list[str]
    updated_at: str


@dataclass(frozen=True)
class ExtractionMeta:
    model: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    finish_reason: str | None = None
    cached: bool = False


def _strings(value: object) -> list[str]:
    """A list of non-empty strings, whatever the model sent."""
    if not isinstance(value, list):
        return []
    return [text for item in value if (text := str(item).strip())]


class Extraction(BaseModel):
    """Structured content of one meeting, as extracted by the LLM."""

    model_config = ConfigDict(extra="ignore")

    summary: str = ""
    participants: list[str] = Field(default_factory=list)
    people_mentioned: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    topics: list[str] = Field(
        default_factory=list, validation_alias=AliasChoices("topics", "key_topics")
    )
    risks: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    key_quotes: list[str] = Field(default_factory=list)

    @field_validator("summary", mode="before")
    @classmethod
    def _summary(cls, value: object) -> str:
        return str(value or "").strip()

    @field_validator(
        "participants", "people_mentioned", "decisions", "topics", "risks",
        "open_questions", "key_quotes", mode="before",
    )
    @classmethod
    def _string_list(cls, value: object) -> list[str]:
        return _strings(value)

    @field_validator("action_items", mode="before")
    @classmethod
    def _items_with_a_task(cls, value: object) -> list[dict]:
        if not isinstance(value, list):
            return []
        return [i for i in value if isinstance(i, dict) and str(i.get("task") or "").strip()]

    @classmethod
    def from_llm(cls, raw: dict, attendees: list[str] | None = None) -> Extraction:
        """Validate raw LLM output and apply the rules the prompt cannot enforce."""
        extraction = cls.model_validate(raw)

        # No participant found: fall back to the calendar attendees.
        if not extraction.participants and attendees:
            extraction.participants = [a for a in attendees if a]

        # A person is never both a participant and "mentioned".
        present = {p.casefold() for p in extraction.participants}
        extraction.people_mentioned = [
            p for p in extraction.people_mentioned if p.casefold() not in present
        ]

        # The summary is what gets embedded: never leave it empty.
        if not extraction.summary:
            parts = []
            if extraction.topics:
                parts.append("Topics: " + ", ".join(extraction.topics[:5]))
            if extraction.decisions:
                parts.append("Decisions: " + "; ".join(extraction.decisions[:5]))
            if extraction.risks:
                parts.append("Risks: " + "; ".join(extraction.risks[:5]))
            extraction.summary = " | ".join(parts)
        return extraction
