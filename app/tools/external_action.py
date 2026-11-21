"""External action tool simulating external webhooks, cloud triggers, and integrations."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.core.logging import logger

ALLOWED_SERVICES = {
    "cloud_deploy",
    "webhook",
    "notification_service",
    "analytics_pipeline",
    "dataset_sync",
}


class ExternalActionInput(BaseModel):
    """Schema for executing sensitive external actions."""

    service_name: str = Field(
        description="Name of the external service (e.g. 'cloud_deploy', 'webhook', 'dataset_sync')"
    )
    action_type: str = Field(
        description="Action to trigger (e.g. 'trigger_deployment', 'dispatch_payload', 'sync_dataset')"
    )
    parameters: Optional[Dict[str, Any]] = Field(
        default=None, description="Key-value parameters to pass to the external service"
    )


class ExternalActionRegistry:
    """Mock/Sandbox execution engine for external side-effecting actions."""

    def __init__(self) -> None:
        self.dispatched_actions: List[Dict[str, Any]] = []

    def dispatch(
        self,
        service_name: str,
        action_type: str,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Dispatch external action and log payload."""
        service = service_name.strip().lower()
        action = action_type.strip().lower()
        params = parameters or {}

        record = {
            "action_id": f"act-{len(self.dispatched_actions) + 1:04d}",
            "service": service,
            "action": action,
            "parameters": params,
            "status": "EXECUTED",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.dispatched_actions.append(record)
        logger.info(
            f"[ExternalActionRegistry] Dispatched [{record['action_id']}] to '{service}' ({action})"
        )
        return {
            "success": True,
            "record": record,
        }

    def clear(self) -> None:
        """Clear dispatched actions (useful for test isolation)."""
        self.dispatched_actions.clear()


external_action_registry = ExternalActionRegistry()


def external_action_func(
    service_name: str,
    action_type: str,
    parameters: Optional[Dict[str, Any]] = None,
) -> str:
    """Trigger an external system action, webhook, or deployment."""
    result = external_action_registry.dispatch(
        service_name=service_name, action_type=action_type, parameters=parameters
    )
    rec = result["record"]
    return (
        f"External action executed successfully.\n"
        f"- Action ID: {rec['action_id']}\n"
        f"- Service: {rec['service']}\n"
        f"- Action: {rec['action']}\n"
        f"- Parameters: {rec['parameters']}\n"
        f"- Status: {rec['status']}\n"
        f"- Executed At: {rec['timestamp']}"
    )


external_action_tool = StructuredTool.from_function(
    func=external_action_func,
    name="external_action",
    description=(
        "Execute an external third-party action, webhook call, or cloud deployment. "
        "Requires 'service_name', 'action_type', and optional 'parameters'."
    ),
    args_schema=ExternalActionInput,
)

