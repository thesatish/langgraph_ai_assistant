"""Human-in-the-Loop Interceptor Node pausing execution via LangGraph interrupt()."""

from typing import Any, Dict, Optional
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from app.agent.state import AgentState
from app.core.logging import logger
from app.hitl.gatekeeper import get_hitl_gatekeeper
from app.hitl.schemas import ApprovalDecision, ApprovalRequest, ApprovalStatus
from app.hitl.service import get_hitl_service


async def hitl_gate_node(
    state: AgentState,
    config: Optional[RunnableConfig] = None,
) -> Dict[str, Any]:
    """Inspect proposed tool calls, interrupt if sensitive, and apply approval decisions."""
    messages = state.get("messages", [])
    if not messages:
        return {"execution_status": "proceed", "pending_approval": None}

    # Find the latest AIMessage containing tool calls
    last_ai_message = None
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            last_ai_message = msg
            break

    if not last_ai_message or not last_ai_message.tool_calls:
        return {"execution_status": "proceed", "pending_approval": None}

    gatekeeper = get_hitl_gatekeeper()
    service = get_hitl_service()
    user_id = state.get("user_id")
    conv_id = state.get("conversation_id")

    for tc in last_ai_message.tool_calls:
        tool_name = tc.get("name")
        tool_args = tc.get("args", {})

        req = gatekeeper.check_requires_approval(
            tool_name=tool_name,
            tool_args=tool_args,
            user_id=user_id,
            conversation_id=conv_id,
        )

        if req:
            logger.warning(
                f"[HITLGateNode] Sensitive action detected: '{tool_name}' ({req.action_type}). "
                f"Pausing execution via interrupt()."
            )
            # Log pending request to audit trail
            service.log_audit_record(request=req, status=ApprovalStatus.PENDING)

            # Interrupt graph execution — yields control to user/caller
            raw_decision = interrupt(req.model_dump(mode="json"))

            # Resumed via Command(resume=decision)
            if isinstance(raw_decision, dict):
                decision = ApprovalDecision.model_validate(raw_decision)
            elif isinstance(raw_decision, ApprovalDecision):
                decision = raw_decision
            else:
                decision = ApprovalDecision(
                    approved=bool(raw_decision),
                    reason=str(raw_decision),
                )

            if decision.approved:
                logger.info(
                    f"[HITLGateNode] Action '{tool_name}' APPROVED by reviewer '{decision.reviewer}'."
                )
                service.log_audit_record(
                    request=req, status=ApprovalStatus.APPROVED, decision=decision
                )

                # Apply user modifications to tool arguments if specified
                if decision.modified_args:
                    tc["args"].update(decision.modified_args)
                    logger.info(
                        f"[HITLGateNode] Updated tool args for '{tool_name}': {tc['args']}"
                    )

                return {
                    "execution_status": "approved",
                    "pending_approval": None,
                }
            else:
                logger.warning(
                    f"[HITLGateNode] Action '{tool_name}' REJECTED by reviewer. "
                    f"Reason: {decision.reason}"
                )
                service.log_audit_record(
                    request=req, status=ApprovalStatus.REJECTED, decision=decision
                )

                # Block tool execution and generate rejection ToolMessage
                rejection_msg = ToolMessage(
                    tool_call_id=tc.get("id", "call_unknown"),
                    name=tool_name,
                    content=(
                        f"Operation rejected by human operator: "
                        f"{decision.reason or 'User declined to approve this operation.'}"
                    ),
                )

                return {
                    "messages": [rejection_msg],
                    "execution_status": "rejected",
                    "pending_approval": None,
                }

    return {"execution_status": "proceed", "pending_approval": None}
