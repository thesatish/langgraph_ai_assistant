"""Data models and schemas for Server-Sent Events (SSE) and Agent Streaming."""

from datetime import datetime, timezone
from enum import Enum
import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class StreamEventType(str, Enum):
    """Event types emitted during agent execution and response streaming."""

    WORKFLOW_STARTED = "workflow_started"
    NODE_START = "node_start"
    NODE_END = "node_end"
    REASONING_STATUS = "reasoning_status"
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"
    TOOL_ERROR = "tool_error"
    CONTENT_DELTA = "token"
    CITATION = "citation"
    APPROVAL_REQUIRED = "approval_required"
    FINAL_RESPONSE = "final_response"
    ERROR = "error"
    DONE = "done"


class StreamEvent(BaseModel):
    """Standardized event envelope emitted across the streaming pipeline."""

    event: StreamEventType
    data: Dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_sse(self) -> str:
        """Format event into standard Server-Sent Events (SSE) wire protocol string."""
        payload = json.dumps(self.data, default=str)
        return f"event: {self.event.value}\ndata: {payload}\n\n"

    @classmethod
    def done_event(cls) -> str:
        """Standard terminal event indicating stream completion."""
        return "event: done\ndata: [DONE]\n\n"

    @classmethod
    def error_event(cls, message: str, code: str = "STREAM_ERROR") -> str:
        """Terminal error event string."""
        payload = json.dumps({"error": message, "code": code})
        return f"event: error\ndata: {payload}\n\n"


class ToolStreamPayload(BaseModel):
    """Payload representing a tool execution event."""

    tool_name: str
    tool_input: Optional[Any] = None
    tool_output: Optional[str] = None
    status: str = "running"
    latency_seconds: Optional[float] = None
    error: Optional[str] = None


class ReasoningStatusPayload(BaseModel):
    """Payload representing intermediate reasoning state without private chain-of-thought."""

    phase: str = "reasoning"
    status_message: str
    tokens_processed: int = 0

