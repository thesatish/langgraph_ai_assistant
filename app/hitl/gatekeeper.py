"""Policy engine and gatekeeper evaluating sensitive actions requiring human approval."""

from typing import Any, Callable, Dict, Optional
from app.core.logging import logger
from app.hitl.schemas import ApprovalRequest, SensitiveActionType


class HITLGatekeeper:
    """Evaluates proposed tool calls against security policies to trigger approval interrupts."""

    def __init__(self) -> None:
        self._custom_rules: Dict[str, Callable[[Dict[str, Any]], bool]] = {}
        self._action_type_overrides: Dict[str, SensitiveActionType] = {}

    def register_sensitive_rule(
        self,
        tool_name: str,
        action_type: SensitiveActionType = SensitiveActionType.CUSTOM,
        condition: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> None:
        """Register a custom sensitive tool rule or condition."""
        self._action_type_overrides[tool_name] = action_type
        if condition:
            self._custom_rules[tool_name] = condition
        logger.debug(f"[HITLGatekeeper] Registered sensitive policy for tool '{tool_name}' ({action_type})")

    def check_requires_approval(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> Optional[ApprovalRequest]:
        """Evaluate if a tool call requires human authorization.

        Returns:
            ApprovalRequest if the operation requires confirmation, else None.
        """
        # 1. Email transmission policy
        if tool_name == "send_email":
            recipient = tool_args.get("recipient", "Unknown")
            subject = tool_args.get("subject", "No subject")
            description = (
                f"Request to send an external email to '{recipient}' with subject '{subject}'."
            )
            return ApprovalRequest(
                action_type=SensitiveActionType.SEND_EMAIL,
                tool_name=tool_name,
                tool_args=tool_args,
                description=description,
                user_id=user_id,
                conversation_id=conversation_id,
            )

        # 2. Database mutation policy
        if tool_name == "database_mutation":
            op = tool_args.get("operation", "modify").upper()
            record_id = tool_args.get("record_id", "new")
            description = (
                f"Request to execute database mutation [{op}] on research record '{record_id}'."
            )
            return ApprovalRequest(
                action_type=SensitiveActionType.DATABASE_MUTATION,
                tool_name=tool_name,
                tool_args=tool_args,
                description=description,
                user_id=user_id,
                conversation_id=conversation_id,
            )

        # 3. External action policy
        if tool_name == "external_action":
            service = tool_args.get("service_name", "External Service")
            act = tool_args.get("action_type", "execute")
            description = (
                f"Request to perform external action '{act}' against third-party service '{service}'."
            )
            return ApprovalRequest(
                action_type=SensitiveActionType.EXTERNAL_ACTION,
                tool_name=tool_name,
                tool_args=tool_args,
                description=description,
                user_id=user_id,
                conversation_id=conversation_id,
            )

        # 4. Long-term memory deletion policy
        if tool_name == "manage_user_memory":
            action = tool_args.get("action", "").lower()
            if action in ("delete", "clear"):
                key = tool_args.get("key", "*")
                description = (
                    f"Request to permanently delete user long-term memory key '{key}'."
                )
                return ApprovalRequest(
                    action_type=SensitiveActionType.MEMORY_DELETION,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    description=description,
                    user_id=user_id,
                    conversation_id=conversation_id,
                )

        # 5. Check custom registered rules
        if tool_name in self._custom_rules:
            condition = self._custom_rules[tool_name]
            if condition(tool_args):
                act_type = self._action_type_overrides.get(
                    tool_name, SensitiveActionType.CUSTOM
                )
                description = (
                    f"Request to execute sensitive operation '{tool_name}' with args {tool_args}."
                )
                return ApprovalRequest(
                    action_type=act_type,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    description=description,
                    user_id=user_id,
                    conversation_id=conversation_id,
                )

        return None


# Global singleton instance
_gatekeeper: Optional[HITLGatekeeper] = None


def get_hitl_gatekeeper() -> HITLGatekeeper:
    """Dependency injection helper returning singleton HITLGatekeeper."""
    global _gatekeeper
    if _gatekeeper is None:
        _gatekeeper = HITLGatekeeper()
    return _gatekeeper

