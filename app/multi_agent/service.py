"""Service orchestrating multi-agent research workflows and audit telemetry."""

from typing import Any, Dict, List, Optional
from langchain_core.messages import HumanMessage

from app.core.logging import logger
from app.multi_agent.graph import get_multi_agent_graph
from app.multi_agent.schemas import AgentContribution, MultiAgentWorkflowResult
from app.multi_agent.state import MultiAgentState


class MultiAgentService:
    """High-level service managing multi-agent research sessions and result aggregation."""

    def __init__(self) -> None:
        pass

    async def run_workflow(
        self,
        topic: str,
        user_id: str,
        conversation_id: str,
        uploaded_document_ids: Optional[List[str]] = None,
    ) -> MultiAgentWorkflowResult:
        """Execute a full multi-agent research and synthesis workflow."""
        graph = get_multi_agent_graph()
        config = {"configurable": {"thread_id": conversation_id}}

        initial_state: MultiAgentState = {
            "messages": [HumanMessage(content=topic)],
            "user_id": user_id,
            "conversation_id": conversation_id,
            "uploaded_document_ids": uploaded_document_ids or [],
            "topic": topic,
            "current_task": None,
            "next_agent": "supervisor",
            "delegation_history": [],
            "research_findings": None,
            "document_findings": None,
            "analysis_findings": None,
            "writer_output": None,
            "final_answer": None,
            "structured_response": None,
            "iteration_count": 0,
            "error": None,
        }

        logger.info(
            f"[MultiAgentService] Launching multi-agent workflow for topic: '{topic[:60]}...' "
            f"(Thread: {conversation_id})"
        )

        final_state = await graph.ainvoke(initial_state, config=config)

        # Parse delegation audit
        delegation_trail: List[AgentContribution] = []
        for raw_contrib in final_state.get("delegation_history", []):
            if isinstance(raw_contrib, dict):
                try:
                    delegation_trail.append(AgentContribution.model_validate(raw_contrib))
                except Exception as e:
                    logger.debug(f"Failed to parse contribution: {e}")

        final_report = (
            final_state.get("writer_output")
            or final_state.get("final_answer")
            or "No final report generated."
        )

        return MultiAgentWorkflowResult(
            topic=topic,
            final_report=final_report,
            delegation_trail=delegation_trail,
            total_iterations=final_state.get("iteration_count", 0),
            research_summary=final_state.get("research_findings"),
            document_summary=final_state.get("document_findings"),
            analysis_summary=final_state.get("analysis_findings"),
            writer_summary=final_state.get("writer_output"),
        )


# Global singleton instance
_multi_agent_service: Optional[MultiAgentService] = None


def get_multi_agent_service() -> MultiAgentService:
    """Dependency injection helper returning singleton MultiAgentService."""
    global _multi_agent_service
    if _multi_agent_service is None:
        _multi_agent_service = MultiAgentService()
    return _multi_agent_service

