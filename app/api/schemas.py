"""Pydantic response schemas for the API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr, field_validator


class HealthResponse(BaseModel):
    status: Literal["ok"]


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: StrictStr = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def question_must_not_be_whitespace(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty")
        return value


class CitationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: StrictStr
    section: StrictStr
    quote: StrictStr


class AskResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: StrictStr
    answered: StrictBool
    answer: StrictStr
    citations: list[CitationResponse]
