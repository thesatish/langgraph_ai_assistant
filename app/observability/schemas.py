"""Data models and schemas for Reliability, Observability, and Telemetry."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TokenUsageMetrics(BaseModel):
    """Token consumption statistics for an invocation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0


class CostEstimate(BaseModel):
    """Estimated monetary cost of token consumption in USD."""

    prompt_cost_usd: float = 0.0
    completion_cost_usd: float = 0.0
    total_cost_usd: float = 0.0
    currency: str = "USD"
    model_name: str = "unknown"
    provider: str = "unknown"


class UsageRecord(BaseModel):
    """Historical usage log entry for an individual LLM invocation."""

    record_id: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    provider: str
    model: str
    tokens: TokenUsageMetrics
    cost: CostEstimate
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class UserUsageSummary(BaseModel):
    """Aggregated usage and expenditure summary for a user or session."""

    user_id: str
    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_seconds: float = 0.0


class RateLimitStatus(BaseModel):
    """Result of a rate limit check."""

    allowed: bool
    remaining_requests: int
    reset_in_seconds: float
    client_id: str
    limit: int


class CacheMetrics(BaseModel):
    """Observability metrics for response caching."""

    hits: int = 0
    misses: int = 0
    hit_ratio: float = 0.0
    total_cached_entries: int = 0


class ValidationResult(BaseModel):
    """Result of LLM response validation."""

    is_valid: bool
    cleaned_content: str
    reason: Optional[str] = None
    repetition_detected: bool = False
    has_thinking_tags: bool = False


class HealthStatus(BaseModel):
    """System health check status report."""

    status: str = "healthy"
    primary_provider: str = "ollama"
    fallback_provider: Optional[str] = None
    redis_connected: bool = False
    langsmith_enabled: bool = False
    details: Dict[str, Any] = Field(default_factory=dict)

