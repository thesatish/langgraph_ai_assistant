"""StateGraph compilation and lifecycle management for LangGraph Agent."""

from typing import List, Optional
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from app.agent.edges import route_after_hitl, route_by_intent, should_continue
from app.agent.nodes import (
    agent_node,
    analyzer_node,
    direct_answer_node,
    error_node,
    synthesizer_node,
)
from app.agent.state import AgentState
from app.core.logging import logger
from app.hitl.interceptor import hitl_gate_node
from app.tools.registry import get_tool_registry


def create_agent_graph(
    checkpointer: Optional[BaseCheckpointSaver] = None,
    tools: Optional[List[BaseTool]] = None,
) -> CompiledStateGraph:
    """Build and compile the production LangGraph Agent StateGraph.

    Architecture:
        [START] -> analyzer
                      | (route_by_intent)
                      +--> direct_answer_node --------+
                      |                               |
                      +--> agent_node <---+           |
                      |        |          |           |
                      |   (should_continue)           |
                      |     |          |  |           |
                      |   [tools]------+  |           |
                      |     |             |           |
                      |     +--> synthesizer_node <---+
                      |                 |
                      +--> error_node ->+
                                        |
                                      [END]
    """
    logger.info("Assembling LangGraph Agent StateGraph.")

    # 1. Initialize StateGraph with typed schema
    workflow = StateGraph(AgentState)

    # 2. Resolve tools for ToolNode
    if tools is None:
        tool_registry = get_tool_registry()
        active_tools = tool_registry.get_all_tools()
    else:
        active_tools = tools

    # 3. Register Graph Nodes
    workflow.add_node("analyzer", analyzer_node)
    workflow.add_node("direct_answer_node", direct_answer_node)
    workflow.add_node("agent_node", agent_node)
    workflow.add_node("hitl_gate", hitl_gate_node)
    workflow.add_node("tools", ToolNode(tools=active_tools, handle_tool_errors=True))
    workflow.add_node("synthesizer_node", synthesizer_node)
    workflow.add_node("error_node", error_node)

    # 4. Connect Graph Edges
    workflow.add_edge(START, "analyzer")

    # Conditional routing from analyzer
    workflow.add_conditional_edges(
        "analyzer",
        route_by_intent,
        {
            "direct_answer_node": "direct_answer_node",
            "agent_node": "agent_node",
            "error_node": "error_node",
        },
    )

    # Direct answer bypasses tool nodes directly into synthesizer
    workflow.add_edge("direct_answer_node", "synthesizer_node")

    # Conditional routing from agent: check approval gate, loop to tools, or finalize
    workflow.add_conditional_edges(
        "agent_node",
        should_continue,
        {
            "hitl_gate": "hitl_gate",
            "tools": "tools",
            "synthesizer_node": "synthesizer_node",
            "error_node": "error_node",
        },
    )

    # Conditional routing from HITL approval gate
    workflow.add_conditional_edges(
        "hitl_gate",
        route_after_hitl,
        {
            "tools": "tools",
            "synthesizer_node": "synthesizer_node",
            "error_node": "error_node",
        },
    )

    # Loop back from tools to agent_node for reflection and synthesis
    workflow.add_edge("tools", "agent_node")

    # Error recovery terminates cleanly
    workflow.add_edge("error_node", END)

    # Finalize execution
    workflow.add_edge("synthesizer_node", END)

    # 5. Compile with checkpoint saver (defaults to MemorySaver if none provided)
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    compiled_graph = workflow.compile(checkpointer=active_checkpointer)
    logger.info("LangGraph Agent compiled successfully.")
    return compiled_graph


_default_checkpointer = MemorySaver()
_default_graph: Optional[CompiledStateGraph] = None


def get_agent_graph(checkpointer: Optional[BaseCheckpointSaver] = None) -> CompiledStateGraph:
    """Retrieve singleton compiled agent graph with short-term memory checkpointer."""
    global _default_graph
    if _default_graph is None or checkpointer is not None:
        active_saver = checkpointer if checkpointer is not None else _default_checkpointer
        _default_graph = create_agent_graph(checkpointer=active_saver)
    return _default_graph

