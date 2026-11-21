"""Pydantic schemas for structured output, schema-based responses, and agent synthesis."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class SourceCitation(BaseModel):
    """Structured citation referencing source document chunks."""

    document_name: str = Field(description="Name or identifier of the cited source document")
    page_number: Optional[int] = Field(
        default=None, description="Page number where the cited information appears"
    )
    snippet: Optional[str] = Field(
        default=None, description="Exact or summarized excerpt supporting the statement"
    )
    score: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Relevance or retrieval similarity score"
    )


class AgentResponse(BaseModel):
    """Standard structured output representation for LangGraph Agent responses."""

    answer: str = Field(description="Synthesized final answer text provided to the user")
    intent: str = Field(
        default="direct_answer",
        description="Detected user intent (e.g. 'direct_answer', 'tool_call', 'document_rag')",
    )
    tools_used: List[str] = Field(
        default_factory=list,
        description="List of tool names executed during the workflow",
    )
    sources: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Source documents, chunks, or citations grounding the response",
    )
    confidence: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Estimated confidence score (0.0 to 1.0) based on grounding and retrieval",
    )
    requires_human_approval: bool = Field(
        default=False,
        description="Whether this or downstream actions require explicit human authorization",
    )
    execution_status: Optional[str] = Field(
        default="completed",
        description="Lifecycle status of the agent workflow (completed, rejected, failed)",
    )
    conversation_id: Optional[str] = Field(
        default=None, description="Session or thread identifier"
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="UTC timestamp of response generation",
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, v: Any) -> float:
        """Ensure confidence remains strictly in the [0.0, 1.0] interval."""
        try:
            val = float(v)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return 0.5


class ResearchReport(BaseModel):
    """Comprehensive structured research synthesis."""

    title: str = Field(description="Title of the research report")
    executive_summary: str = Field(description="High-level executive overview of findings")
    key_findings: List[str] = Field(
        description="Core conclusions, takeaways, and evidentiary points"
    )
    methodology: Optional[str] = Field(
        default=None, description="Description of research or retrieval methodology applied"
    )
    limitations: Optional[str] = Field(
        default=None, description="Known uncertainties, caveats, or scope constraints"
    )
    sources: List[Dict[str, Any]] = Field(
        default_factory=list, description="Referenced literature, documents, or data sources"
    )
    confidence_score: float = Field(
        default=0.85, ge=0.0, le=1.0, description="Overall confidence score for the report"
    )


class FactItem(BaseModel):
    """An individual extracted factual assertion."""

    statement: str = Field(description="Factual claim or assertion")
    entity: Optional[str] = Field(default=None, description="Primary subject entity")
    verified: bool = Field(default=True, description="Whether supported by evidence")
    source: Optional[str] = Field(default=None, description="Source citation reference")


class FactExtractionResult(BaseModel):
    """Structured extraction of entities, facts, and temporal markers from text."""

    facts: List[FactItem] = Field(
        default_factory=list, description="List of discrete facts extracted"
    )
    entities_mentioned: List[str] = Field(
        default_factory=list, description="Named entities identified in the context"
    )
    temporal_references: List[str] = Field(
        default_factory=list, description="Dates, time periods, or temporal expressions"
    )
    overall_confidence: float = Field(
        default=0.9, ge=0.0, le=1.0, description="Extraction confidence score"
    )
