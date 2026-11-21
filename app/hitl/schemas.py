"""Data models and schemas for Human-in-the-Loop approval workflows."""

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional
import uuid
from pydantic import BaseModel, Field


class SensitiveActionType(str, Enum):
    """Categorization of sensitive operations requiring human authorization."""

    DATABASE_MUTATION = "database_mutation"
    SEND_EMAIL = "send_email"
    EXTERNAL_ACTION = "external_action"
    MEMORY_DELETION = "memory_deletion"
    CUSTOM = "custom"


class ApprovalStatus(str, Enum):
    """Lifecycle state of an approval request."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class ApprovalRequest(BaseModel):
    """Payload presented to a human reviewer when an execution is interrupted."""

    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    action_type: SensitiveActionType
    tool_name: str
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    description: str
    user_id: Optional[str] = None
    conversation_id: Optional[str] = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    requires_approval: bool = True

    model_config = {"frozen": False}


class ApprovalDecision(BaseModel):
    """Human reviewer response used to resume interrupted agent execution."""

    approved: bool
    reason: Optional[str] = None
    modified_args: Optional[Dict[str, Any]] = None
    reviewer: Optional[str] = None
    decided_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class HITLAuditRecord(BaseModel):
    """Audit trail record persisted for compliance and tracking."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    request_id: str
    user_id: str
    conversation_id: str
    action_type: str
    tool_name: str
    tool_args: Dict[str, Any]
    status: ApprovalStatus
    reviewer: Optional[str] = None
    decision_reason: Optional[str] = None
    created_at: str
    decided_at: Optional[str] = None

