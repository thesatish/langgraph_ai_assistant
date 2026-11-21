"""Conditional edge routing logic for LangGraph Agent."""

from typing import Literal
from langchain_core.messages import AIMessage

from app.agent.state import AgentState
from app.core.logging import logger


def route_by_intent(
    state: AgentState,
) -> Literal["direct_answer_node", "agent_node", "error_node"]:
    """Route from analyzer_node based on detected intent."""
    if state.get("error"):
        logger.warning(f"[route_by_intent] State contains error, routing to error_node: {state.get('error')}")
        return "error_node"

    intermediate = state.get("intermediate_results", {})
    intent = intermediate.get("intent", "direct_answer")

    if intent == "direct_answer":
        logger.debug("[route_by_intent] Routing to direct_answer_node (fast path)")
        return "direct_answer_node"
    else:
        logger.debug(f"[route_by_intent] Routing to agent_node with intent: {intent}")
        return "agent_node"


def should_continue(
    state: AgentState,
) -> Literal["hitl_gate", "tools", "synthesizer_node", "error_node"]:
    """Determine whether to route to HITL approval gate, invoke tools, or finalize."""
    if state.get("error"):
        logger.warning(f"[should_continue] State contains error, routing to error_node: {state.get('error')}")
        return "error_node"

    messages = state.get("messages", [])
    if not messages:
        return "synthesizer_node"

    last_message = messages[-1]

    # Check for tool_calls in the last message
    if isinstance(last_message, AIMessage) and getattr(last_message, "tool_calls", None):
        logger.info(
            f"[should_continue] Detected {len(last_message.tool_calls)} tool call(s)."
        )
        # Check if any proposed tool requires human approval
        try:
            from app.hitl.gatekeeper import get_hitl_gatekeeper
            gatekeeper = get_hitl_gatekeeper()
            user_id = state.get("user_id")
            conv_id = state.get("conversation_id")
            for tc in getattr(last_message, "tool_calls", []):
                req = gatekeeper.check_requires_approval(
                    tool_name=tc.get("name"),
                    tool_args=tc.get("args", {}),
                    user_id=user_id,
                    conversation_id=conv_id,
                )
                if req:
                    logger.info(
                        f"[should_continue] Sensitive tool '{tc.get('name')}' requires approval. Routing to hitl_gate."
                    )
                    return "hitl_gate"
        except Exception as e:
            logger.error(f"[should_continue] Error checking approval policies: {e}", exc_info=True)

        return "tools"

    logger.debug("[should_continue] No tool calls detected. Routing to synthesizer_node.")
    return "synthesizer_node"


def route_after_hitl(
    state: AgentState,
) -> Literal["tools", "synthesizer_node", "error_node"]:
    """Route from hitl_gate based on approval outcome."""
    if state.get("error"):
        return "error_node"

    status = state.get("execution_status")
    if status in ("approved", "proceed"):
        logger.debug(f"[route_after_hitl] Action authorized ({status}). Routing to tools.")
        return "tools"
    elif status == "rejected":
        logger.debug("[route_after_hitl] Action rejected by reviewer. Routing to synthesizer_node.")
        return "synthesizer_node"
    else:
        logger.debug(f"[route_after_hitl] Status '{status}'. Defaulting to synthesizer_node.")
        return "synthesizer_node"

