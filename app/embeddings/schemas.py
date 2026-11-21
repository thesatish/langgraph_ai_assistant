"""Embedding model schemas and data models."""

from typing import List, Optional
from pydantic import BaseModel, Field


class EmbeddingInfo(BaseModel):
    """Metadata for the configured embedding model."""
    provider: str
    model: str
    base_url: str
    dimension: Optional[int] = None


class EmbeddingResult(BaseModel):
    """Result of an embedding vector calculation."""
    dimension: int
    vector: List[float] = Field(default_factory=list)

