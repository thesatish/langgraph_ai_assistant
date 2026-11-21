"""Data models and schemas for Advanced RAG techniques."""

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator

from app.rag.schemas import RetrievedChunk


class RAGStrategy(str, Enum):
    """Supported Advanced RAG retrieval and processing strategies."""

    BASIC = "basic"
    MULTI_QUERY = "multi_query"
    QUERY_REWRITE = "query_rewrite"
    HYBRID = "hybrid"
    MMR = "mmr"
    CONTEXTUAL_COMPRESSION = "contextual_compression"
    RERANKING = "reranking"
    PARENT_CHILD = "parent_child"
    METADATA_FILTERING = "metadata_filtering"
    SELF_QUERY = "self_query"
    CRAG = "crag"


class DocumentRelevanceGrade(str, Enum):
    """Relevance classification for Corrective RAG (CRAG)."""

    RELEVANT = "relevant"
    AMBIGUOUS = "ambiguous"
    IRRELEVANT = "irrelevant"


class ChunkRelevanceScore(BaseModel):
    """Scoring record for an individual chunk evaluated by a reranker or grader."""

    chunk_id: str
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    grade: DocumentRelevanceGrade = DocumentRelevanceGrade.RELEVANT
    rationale: Optional[str] = None

    @field_validator("score", mode="before")
    @classmethod
    def clamp_score(cls, v: Any) -> float:
        try:
            val = float(v)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return 0.5


class AdvancedRAGResult(BaseModel):
    """Result returned by an advanced retrieval workflow."""

    query: str
    original_query: Optional[str] = None
    strategy_used: RAGStrategy
    chunks: List[RetrievedChunk] = Field(default_factory=list)
    total_found: int = 0
    rewritten_queries: Optional[List[str]] = None
    applied_filters: Optional[Dict[str, Any]] = None
    sufficiency_score: float = 1.0
    fallback_applied: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("sufficiency_score", mode="before")
    @classmethod
    def clamp_sufficiency(cls, v: Any) -> float:
        try:
            val = float(v)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return 1.0


class SelfQueryParseResult(BaseModel):
    """Result of parsing a natural language query into semantic query and filters."""

    semantic_query: str
    extracted_filters: Dict[str, Any] = Field(default_factory=dict)
    filter_reasoning: Optional[str] = None


class RetrievalEvaluationMetrics(BaseModel):
    """Quantitative evaluation metrics for retrieved context."""

    context_relevance: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Proportion of retrieved content relevant to query"
    )
    context_sufficiency: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Sufficiency of context to answer the question"
    )
    citation_precision: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Accuracy of document and page citations"
    )
    faithfulness_score: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Answer groundedness against provided context"
    )
    overall_score: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("context_relevance", "context_sufficiency", "citation_precision", "faithfulness_score", "overall_score", mode="before")
    @classmethod
    def clamp_eval_metric(cls, v: Any) -> float:
        try:
            val = float(v)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return 0.5


class ParentChildPassage(BaseModel):
    """Full parent passage and its indexed child chunk IDs."""

    parent_id: str
    document_id: str
    filename: str
    page_number: int
    content: str
    child_chunk_ids: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
