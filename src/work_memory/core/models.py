"""
Models shared by ingestion (which writes them) and query (which reads them).
"""

from __future__ import annotations

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

UNKNOWN_OWNER = "Unknown"


class ActionItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    owner: str = UNKNOWN_OWNER
    task: str
    # "deadline" is the key of the first extraction schema; points indexed
    # with it are still readable.
    due_date: str | None = Field(default=None, validation_alias=AliasChoices("due_date", "deadline"))

    @field_validator("owner", mode="before")
    @classmethod
    def _owner(cls, value: object) -> str:
        return str(value or "").strip() or UNKNOWN_OWNER

    @field_validator("task", mode="before")
    @classmethod
    def _task(cls, value: object) -> str:
        return str(value or "").strip()

    @field_validator("due_date", mode="before")
    @classmethod
    def _due_date(cls, value: object) -> str | None:
        text = str(value).strip() if value is not None else ""
        return text or None
