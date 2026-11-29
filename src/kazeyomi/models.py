"""Pydantic models for normalized records produced by the source modules."""
from __future__ import annotations

from pydantic import BaseModel, Field


class CharacterRecord(BaseModel):
    """A character as seen by one source, before entity resolution."""

    source: str
    source_id: str
    source_url: str | None = None
    name: str
    native_name: str | None = None
    aliases: list[str] = Field(default_factory=list)
    gender: str | None = None
    age: str | None = None
    favourites: int | None = None
    image_url: str | None = None
    texts: dict[str, str] = Field(default_factory=dict)  # kind -> text
    tags: dict[str, float] = Field(default_factory=dict)  # tag -> weight
    tropes: list[tuple[str, str | None, str | None]] = Field(default_factory=list)  # (trope, url, snippet)
    anime: list[tuple[int, str | None]] = Field(default_factory=list)  # (anime_id, role)
    raw_path: str | None = None
