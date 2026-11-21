"""Pydantic schemas and data models for Conversation Memory (Short-Term and Long-Term)."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MemoryCategory(str, Enum):
    """Categorization of long-term user memories."""
    PREFERENCE = "preference"      # User preferences (e.g. formatting, style, language, tone)
    FACT = "fact"                  # Verified user facts (e.g. workplace, role, background)
    RESEARCH = "research"          # Ongoing research domains, topics of interest
    INSTRUCTION = "instruction"    # Persistent behavioral directives for the assistant


class UserMemory(BaseModel):
    """Data model representing a stored long-term memory entry."""

    id: str = Field(..., description="Unique UUID for memory entry")
    user_id: str = Field(..., description="Unique tenant user identifier for isolation")
    category: MemoryCategory = Field(
        default=MemoryCategory.FACT,
        description="Category classification of the memory entry",
    )
    key: str = Field(..., description="Unique semantic key or identifier for this user fact")
    value: str = Field(..., description="Detailed textual memory content")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary supplementary metadata",
    )
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 creation timestamp",
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 last update timestamp",
    )


class MemorySearchResult(BaseModel):
    """Result of semantic or keyword search over long-term memories."""

    memory: UserMemory
    score: float = Field(default=1.0, description="Similarity score (higher indicates greater relevance)")


class SessionMetadata(BaseModel):
    """Metadata tracking conversation sessions across multiple threads."""

    conversation_id: str = Field(..., description="Unique conversation thread ID")
    user_id: str = Field(..., description="User ID owning the conversation")
    title: str = Field(default="New Conversation", description="Human-readable conversation title")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Creation timestamp",
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="Last activity timestamp",
    )
    message_count: int = Field(default=0, description="Total messages in thread")
    last_message: Optional[str] = Field(default=None, description="Snippet of the most recent message")

