"""Pydantic schemas for PDF processing, document ingestion, and RAG retrieval."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata attached to extracted document chunks."""
    document_id: str = Field(description="Unique UUID of the uploaded document")
    filename: str = Field(description="Original filename of the uploaded document")
    file_type: str = Field(default="pdf", description="File extension / MIME type")
    file_size_bytes: int = Field(default=0, description="Size of original file in bytes")
    page_number: int = Field(default=1, description="1-indexed page number where chunk originates")
    total_pages: int = Field(default=1, description="Total pages in the parent document")
    chunk_index: int = Field(default=0, description="0-indexed sequence position of the chunk")
    user_id: Optional[str] = Field(default=None, description="Owner user ID for multi-tenant isolation")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 timestamp of chunk creation",
    )


class IngestionResult(BaseModel):
    """Result summary produced after document ingestion and vectorization."""
    document_id: str
    filename: str
    total_pages: int
    total_chunks: int
    chunk_ids: List[str]
    status: str = "success"
    error: Optional[str] = None


class RetrievedChunk(BaseModel):
    """Individual retrieved text passage with provenance metadata and relevance score."""
    chunk_id: str
    content: str
    document_id: str
    filename: str
    page_number: int
    score: float = Field(description="Relevance or similarity score (e.g. cosine distance or cosine similarity)")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RAGSearchFilter(BaseModel):
    """Filters applied during vector retrieval."""
    document_ids: Optional[List[str]] = None
    user_id: Optional[str] = None
    page_numbers: Optional[List[int]] = None


class RAGSearchResult(BaseModel):
    """Aggregated search result returned by the RAG retrieval engine."""
    query: str
    chunks: List[RetrievedChunk]
    total_found: int
    retrieval_strategy: str = "similarity"

