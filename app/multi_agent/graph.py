"""LangGraph StateGraph assembly and compilation for Multi-Agent Architecture."""

from typing import Any, Dict, Literal, Optional
from langchain_core.messages import AIMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.core.logging import logger
from app.multi_agent.agents import (
    data_analyst_agent_node,
    document_agent_node,
    research_agent_node,
    writer_agent_node,
)
from app.multi_agent.schemas import AgentRole
from app.multi_agent.state import MultiAgentState
from app.multi_agent.supervisor import supervisor_node


def route_supervisor(
    state: MultiAgentState,
) -> Literal[
    "research_agent",
    "document_agent",
    "data_analyst_agent",
    "writer_agent",
    "synthesizer",
]:
    """Conditional routing edge determining the next active specialist."""
    next_act = state.get("next_agent", "FINISH")

    if next_act == AgentRole.RESEARCH_AGENT.value:
        return "research_agent"
    elif next_act == AgentRole.DOCUMENT_AGENT.value:
        return "document_agent"
    elif next_act == AgentRole.DATA_ANALYST_AGENT.value:
        return "data_analyst_agent"
    elif next_act == AgentRole.WRITER_AGENT.value:
        return "writer_agent"
    else:
        return "synthesizer"


async def multi_agent_synthesizer_node(state: MultiAgentState) -> Dict[str, Any]:
    """Final synthesizer aggregating reports, citations, and structured metadata."""
    logger.info("[MultiAgentSynthesizer] Finalizing multi-agent orchestration session.")
    final_text = (
        state.get("writer_output")
        or state.get("final_answer")
        or "Multi-agent research session concluded with no final text."
    )

    # Build structured response representation
    structured_dict = None
    try:
        from app.structured.service import get_structured_output_service
        structured_svc = get_structured_output_service()
        mock_agent_state = {
            "final_answer": final_text,
            "intermediate_results": {"intent": "multi_agent_research"},
            "selected_tools": [
                c.get("tools_used", [])
                for c in state.get("delegation_history", [])
                if isinstance(c, dict)
            ],
            "retrieved_documents": [],
            "execution_status": "completed",
            "conversation_id": state.get("conversation_id"),
        }
        # Flatten tools list
        tools_flat = []
        for c in state.get("delegation_history", []):
            if isinstance(c, dict):
                tools_flat.extend(c.get("tools_used", []))
        mock_agent_state["selected_tools"] = list(set(tools_flat))

        structured_dict = structured_svc.build_agent_response(mock_agent_state).model_dump()
    except Exception as e:
        logger.debug(f"Structured response generation skipped for multi-agent: {e}")

    # Record turn to short-term memory if available
    user_id = state.get("user_id")
    conv_id = state.get("conversation_id")
    if user_id and conv_id:
        try:
            from app.memory.short_term import get_short_term_memory_manager
            short_term_mgr = get_short_term_memory_manager()
            await short_term_mgr.record_turn(
                conversation_id=conv_id,
                user_id=user_id,
                last_message=final_text[:200],
                message_count=len(state.get("messages", [])),
            )
        except Exception as e:
            logger.debug(f"Session turn recording skipped: {e}")

    return {
        "final_answer": final_text,
        "structured_response": structured_dict,
    }


def create_multi_agent_graph(
    checkpointer: Optional[BaseCheckpointSaver] = None,
) -> CompiledStateGraph:
    """Compile the hierarchical supervisor Multi-Agent StateGraph.

    Architecture:
        [START] -> supervisor
                     | (route_supervisor)
                     +--> research_agent ----+
                     |                       |
                     +--> document_agent ----+--> (loop back to supervisor)
                     |                       |
                     +--> data_analyst_agent +
                     |
                     +--> writer_agent ----+
                     |                     |
                     +--> synthesizer <----+
                              |
                            [END]
    """
    logger.info("Assembling Multi-Agent StateGraph.")
    workflow = StateGraph(MultiAgentState)

    # 1. Register Nodes
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("research_agent", research_agent_node)
    workflow.add_node("document_agent", document_agent_node)
    workflow.add_node("data_analyst_agent", data_analyst_agent_node)
    workflow.add_node("writer_agent", writer_agent_node)
    workflow.add_node("synthesizer", multi_agent_synthesizer_node)

    # 2. Connect Edges
    workflow.add_edge(START, "supervisor")

    # Conditional routing from supervisor
    workflow.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "research_agent": "research_agent",
            "document_agent": "document_agent",
            "data_analyst_agent": "data_analyst_agent",
            "writer_agent": "writer_agent",
            "synthesizer": "synthesizer",
        },
    )

    # Loop back from worker specialists to supervisor
    workflow.add_edge("research_agent", "supervisor")
    workflow.add_edge("document_agent", "supervisor")
    workflow.add_edge("data_analyst_agent", "supervisor")

    # Writer agent forwards to synthesizer
    workflow.add_edge("writer_agent", "synthesizer")

    # Synthesizer completes execution
    workflow.add_edge("synthesizer", END)

    # 3. Compile with checkpointer
    active_saver = checkpointer if checkpointer is not None else MemorySaver()
    compiled_graph = workflow.compile(checkpointer=active_saver)
    logger.info("Multi-Agent StateGraph compiled successfully.")
    return compiled_graph


# Global default multi-agent graph
_default_multi_agent_graph: Optional[CompiledStateGraph] = None


def get_multi_agent_graph(
    checkpointer: Optional[BaseCheckpointSaver] = None,
) -> CompiledStateGraph:
    """Retrieve singleton compiled Multi-Agent graph."""
    global _default_multi_agent_graph
    if _default_multi_agent_graph is None or checkpointer is not None:
        _default_multi_agent_graph = create_multi_agent_graph(checkpointer=checkpointer)
    return _default_multi_agent_graph

