"""Pydantic request and response schemas for the HTTP API (TDD section 7)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Maximum allowed length for user messages and edited drafts (SEC-5).
MAX_TEXT_LENGTH = 2000


class HealthResponse(BaseModel):
    """Response for ``GET /health``."""

    status: Literal["ok"]
    db: bool


class ThreadCreateResponse(BaseModel):
    """Response for ``POST /threads``."""

    thread_id: str


class MessageRequest(BaseModel):
    """Body for ``POST /threads/{thread_id}/messages``."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH)
    language: Literal["tr", "en"] | None = None

    @field_validator("text")
    @classmethod
    def _reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace only")
        return value


class ResumeRequest(BaseModel):
    """Body for ``POST /threads/{thread_id}/resume``."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "edit", "reject"]
    text: str | None = Field(default=None, max_length=MAX_TEXT_LENGTH)

    @model_validator(mode="after")
    def _validate_edit_text(self) -> ResumeRequest:
        if self.action == "edit" and (self.text is None or not self.text.strip()):
            raise ValueError("text is required when action is 'edit'")
        return self


class CitationItem(BaseModel):
    """One citation attached to an ``answer`` SSE event (TDD section 7)."""

    chunk_id: str
    doc_id: str
    page: int
    text: str = ""
    source_url: str = ""


class ThreadMessage(BaseModel):
    """One persisted message returned by ``GET /threads/{thread_id}``."""

    role: Literal["human", "ai", "system", "tool"]
    content: str


class ThreadStateResponse(BaseModel):
    """Response for ``GET /threads/{thread_id}``."""

    thread_id: str
    messages: list[ThreadMessage]
    pending_interrupt: dict[str, Any] | None = None
