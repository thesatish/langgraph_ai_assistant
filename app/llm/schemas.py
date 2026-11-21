"""LLM data models, schemas, and usage telemetry models."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ModelInfo(BaseModel):
    """Metadata regarding an LLM provider and model."""
    provider: str
    model: str
    base_url: str
    temperature: float
    timeout: float
    supports_tools: bool = True
    supports_streaming: bool = True


class TokenUsage(BaseModel):
    """Token consumption statistics for an invocation."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_seconds: float = 0.0


class LLMExecutionResult(BaseModel):
    """Normalized response envelope returned across providers."""
    content: str
    model_name: str
    provider: str
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    additional_kwargs: Dict[str, Any] = Field(default_factory=dict)

