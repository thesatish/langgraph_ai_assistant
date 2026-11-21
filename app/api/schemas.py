"""Pydantic request and response schemas for FastAPI endpoints."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ============================================================================
# Auth Schemas
# ============================================================================

class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=50, description="Unique username")
    email: str = Field(description="User email address")
    password: str = Field(min_length=6, description="User password")
    full_name: Optional[str] = Field(default=None, description="Full display name")


class LoginRequest(BaseModel):
    username: str = Field(description="Username or email")
    password: str = Field(description="User password")


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    username: str
    email: str
    message: str = "Authentication successful"


class UserProfile(BaseModel):
    user_id: str
    username: str
    email: str
    full_name: Optional[str] = None
    created_at: str


# ============================================================================
# Document Management Schemas
# ============================================================================

class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    file_size_bytes: int
    total_pages: int
    total_chunks: int
    status: str = "indexed"
    message: str = "Document processed and indexed into vector database."


class DocumentListItem(BaseModel):
    document_id: str
    filename: str
    file_size_bytes: int
    total_pages: int
    total_chunks: int
    user_id: str
    uploaded_at: str


class DocumentListResponse(BaseModel):
    documents: List[DocumentListItem]
    total: int


class DocumentDetailResponse(BaseModel):
    document_id: str
    filename: str
    file_size_bytes: int
    total_pages: int
    total_chunks: int
    user_id: str
    uploaded_at: str
    sample_chunks: List[Dict[str, Any]] = Field(default_factory=list)


class DocumentDeleteResponse(BaseModel):
    document_id: str
    success: bool
    message: str


# ============================================================================
# Chat & Agent Schemas
# ============================================================================

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, description="User message or prompt")
    thread_id: Optional[str] = Field(default=None, description="Conversation session ID")
    user_id: Optional[str] = Field(default=None, description="User ID for multi-tenant isolation")
    stream: bool = Field(default=False, description="Whether to stream response via SSE")
    model: Optional[str] = Field(default=None, description="Optional model override")


class ChatResponse(BaseModel):
    thread_id: str
    response: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    intent: Optional[str] = None
    execution_time_seconds: float = 0.0
    pending_approval: Optional[Dict[str, Any]] = None
    token_usage: Optional[Dict[str, Any]] = None


class ChatResumeRequest(BaseModel):
    thread_id: str = Field(description="Conversation thread ID pending approval")
    approved: bool = Field(description="Approval decision: True to execute, False to reject")
    reason: Optional[str] = Field(default=None, description="Optional feedback or rejection reason")
    reviewer: Optional[str] = Field(default="user", description="Identity of the approver")
    user_id: Optional[str] = Field(default=None, description="User ID")


class ChatMessageItem(BaseModel):
    role: str
    content: str
    timestamp: Optional[str] = None
    citations: Optional[List[Dict[str, Any]]] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None


class ChatHistoryResponse(BaseModel):
    thread_id: str
    user_id: str
    messages: List[ChatMessageItem]
    total: int


# ============================================================================
# Multi-Agent Workflow Schemas
# ============================================================================

class MultiAgentResearchRequest(BaseModel):
    topic: str = Field(min_length=3, description="Complex research topic or query")
    thread_id: Optional[str] = Field(default=None, description="Workflow thread ID")
    user_id: Optional[str] = Field(default=None, description="User ID")
    uploaded_document_ids: Optional[List[str]] = Field(
        default=None, description="Document IDs to scope research to"
    )


class MultiAgentResearchResponse(BaseModel):
    thread_id: str
    topic: str
    final_report: str
    total_iterations: int
    contributions: List[Dict[str, Any]] = Field(default_factory=list)
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    structured_response: Optional[Dict[str, Any]] = None
    duration_seconds: float = 0.0


# ============================================================================
# Telemetry, Health & Evaluation Schemas
# ============================================================================

class HealthResponse(BaseModel):
    status: str
    version: str = "1.0.0"
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    details: Dict[str, Any] = Field(default_factory=dict)


class TelemetryResponse(BaseModel):
    user_id: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    total_requests: int
    cache_hits: int
    cache_misses: int
    hit_ratio: float
    rate_limit_remaining: int


class BenchmarkRequest(BaseModel):
    dataset_name: Optional[str] = Field(
        default="research_rag_benchmark",
        description="Dataset identifier to benchmark against",
    )


class BenchmarkResponse(BaseModel):
    benchmark_name: str
    total_samples: int
    mean_overall_score: float
    metrics: Dict[str, float]
    report_markdown: str

