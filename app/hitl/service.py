"""Service managing Human-in-the-Loop interruptions, audit logging, and resumption."""

from datetime import datetime, timezone
import json
import sqlite3
from typing import Any, Dict, List, Optional
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.core.logging import logger
from app.hitl.schemas import (
    ApprovalDecision,
    ApprovalRequest,
    ApprovalStatus,
    HITLAuditRecord,
    SensitiveActionType,
)

DEFAULT_DB_PATH = "./data/app.db"


class HITLService:
    """Manages HITL workflow state inspection, decision application, and audit persistence."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """Initialize SQLite audit trail table."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS hitl_audit_records (
                    id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    tool_args TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reviewer TEXT,
                    decision_reason TEXT,
                    created_at TEXT NOT NULL,
                    decided_at TEXT
                )
                """
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"[HITLService] Failed to initialize audit table: {e}")

    def log_audit_record(
        self,
        request: ApprovalRequest,
        status: ApprovalStatus,
        decision: Optional[ApprovalDecision] = None,
    ) -> None:
        """Persist approval lifecycle event into the database audit log."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            record_id = f"audit-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
            decided_at = decision.decided_at if decision else None
            reviewer = decision.reviewer if decision else None
            reason = decision.reason if decision else None

            cursor.execute(
                """
                INSERT INTO hitl_audit_records (
                    id, request_id, user_id, conversation_id, action_type,
                    tool_name, tool_args, status, reviewer, decision_reason,
                    created_at, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_id,
                    request.request_id,
                    request.user_id or "anonymous",
                    request.conversation_id or "default-thread",
                    request.action_type.value
                    if isinstance(request.action_type, SensitiveActionType)
                    else str(request.action_type),
                    request.tool_name,
                    json.dumps(request.tool_args),
                    status.value,
                    reviewer,
                    reason,
                    request.created_at,
                    decided_at,
                ),
            )
            conn.commit()
            conn.close()
            logger.info(
                f"[HITLService] Recorded audit event for request '{request.request_id}' -> status '{status.value}'"
            )
        except Exception as e:
            logger.error(f"[HITLService] Failed to record audit log: {e}")

    def inspect_pending_interrupt(
        self,
        graph: CompiledStateGraph,
        thread_id: str,
    ) -> Optional[ApprovalRequest]:
        """Inspect checkpointer state for any pending interrupt on the specified thread."""
        config = {"configurable": {"thread_id": thread_id}}
        state_snapshot = graph.get_state(config)

        if not state_snapshot or not state_snapshot.tasks:
            return None

        for task in state_snapshot.tasks:
            if getattr(task, "interrupts", None):
                for intr in task.interrupts:
                    val = getattr(intr, "value", None)
                    if isinstance(val, dict) and "action_type" in val:
                        try:
                            return ApprovalRequest.model_validate(val)
                        except Exception as e:
                            logger.warning(
                                f"[HITLService] Failed to parse interrupt value to ApprovalRequest: {e}"
                            )
        return None

    async def resume_workflow(
        self,
        graph: CompiledStateGraph,
        thread_id: str,
        decision: ApprovalDecision,
    ) -> Dict[str, Any]:
        """Resume an interrupted graph using Command(resume=decision)."""
        config = {"configurable": {"thread_id": thread_id}}
        decision_payload = decision.model_dump()
        logger.info(
            f"[HITLService] Resuming thread '{thread_id}' with decision: approved={decision.approved}"
        )
        result = await graph.ainvoke(
            Command(resume=decision_payload),
            config=config,
        )
        return result

    def get_audit_records_for_user(
        self, user_id: str, limit: int = 50
    ) -> List[Dict[str, Any]]:
        """Retrieve audit log history for a specific user."""
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT * FROM hitl_audit_records
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            )
            rows = cursor.fetchall()
            conn.close()
            return [dict(r) for r in rows]
        except Exception as e:
            logger.error(f"[HITLService] Failed to query audit records: {e}")
            return []


# Global singleton instance
_hitl_service: Optional[HITLService] = None


def get_hitl_service() -> HITLService:
    """Dependency injection helper returning singleton HITLService."""
    global _hitl_service
    if _hitl_service is None:
        _hitl_service = HITLService()
    return _hitl_service

