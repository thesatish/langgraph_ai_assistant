"""Tests for LangGraph Agent Graph, nodes, routing edges, and checkpoint memory."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.builder import create_agent_graph
from app.agent.edges import route_by_intent, should_continue
from app.agent.nodes import analyze_intent, error_node, synthesizer_node
from app.agent.state import AgentState


def test_intent_analyzer_patterns():
    # Calculator intent
    res_calc = analyze_intent("What is 25% of 5000?")
    assert res_calc["intent"] == "tool_call"
    assert "calculator" in res_calc["suggested_tools"]

    res_math = analyze_intent("Calculate 150 * 4 + 20")
    assert res_math["intent"] == "tool_call"
    assert "calculator" in res_math["suggested_tools"]

    # DateTime intent
    res_time = analyze_intent("What is the current time in UTC?")
    assert res_time["intent"] == "tool_call"
    assert "datetime_tool" in res_time["suggested_tools"]

    res_days = analyze_intent("How many days between 2026-01-01 and 2026-12-31?")
    assert res_days["intent"] == "tool_call"
    assert "datetime_tool" in res_days["suggested_tools"]

    # Document RAG intent
    res_doc = analyze_intent("What does the uploaded PDF say on page 3?", has_documents=True)
    assert res_doc["intent"] == "document_rag"

    # Direct answer intent
    res_direct = analyze_intent("What is LangGraph?")
    assert res_direct["intent"] == "direct_answer"

    res_greet = analyze_intent("Hello assistant!")
    assert res_greet["intent"] == "direct_answer"


def test_routing_by_intent():
    # Direct answer routing
    state_direct: AgentState = {
        "messages": [HumanMessage(content="Hello")],
        "user_id": "u1",
        "conversation_id": "c1",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "analyzed",
        "intermediate_results": {"intent": "direct_answer"},
        "final_answer": None,
        "error": None,
    }
    assert route_by_intent(state_direct) == "direct_answer_node"

    # Tool call routing
    state_tool: AgentState = {
        "messages": [HumanMessage(content="Calculate 2+2")],
        "user_id": "u1",
        "conversation_id": "c1",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "analyzed",
        "intermediate_results": {"intent": "tool_call"},
        "final_answer": None,
        "error": None,
    }
    assert route_by_intent(state_tool) == "agent_node"

    # Error routing
    state_err: AgentState = {
        "messages": [],
        "user_id": "u1",
        "conversation_id": "c1",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "error",
        "intermediate_results": {},
        "final_answer": None,
        "error": "Simulated failure",
    }
    assert route_by_intent(state_err) == "error_node"


def test_should_continue_logic():
    # Message with tool calls
    ai_with_tools = AIMessage(
        content="",
        tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "call_1"}],
    )
    state_tools: AgentState = {
        "messages": [HumanMessage(content="Calculate 2+2"), ai_with_tools],
        "user_id": "u1",
        "conversation_id": "c1",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": ["calculator"],
        "execution_status": "calling_tools",
        "intermediate_results": {},
        "final_answer": None,
        "error": None,
    }
    assert should_continue(state_tools) == "tools"

    # Message without tool calls
    ai_done = AIMessage(content="The result is 4.")
    state_done: AgentState = {
        "messages": [HumanMessage(content="Calculate 2+2"), ai_done],
        "user_id": "u1",
        "conversation_id": "c1",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": ["calculator"],
        "execution_status": "agent_answered",
        "intermediate_results": {},
        "final_answer": None,
        "error": None,
    }
    assert should_continue(state_done) == "synthesizer_node"


@pytest.mark.asyncio
async def test_error_node_recovery():
    state: AgentState = {
        "messages": [],
        "user_id": "u1",
        "conversation_id": "c1",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "error",
        "intermediate_results": {},
        "final_answer": None,
        "error": "Database connection timed out",
    }
    result = await error_node(state)
    assert result["execution_status"] == "failed"
    assert "Database connection timed out" in result["final_answer"]


@pytest.mark.asyncio
async def test_synthesizer_node_cleaning():
    raw_response = "<think>Calculating 25% of 5000 gives 1250.</think>The answer is 1250."
    state: AgentState = {
        "messages": [AIMessage(content=raw_response)],
        "user_id": "u1",
        "conversation_id": "c1",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": ["calculator"],
        "execution_status": "agent_answered",
        "intermediate_results": {},
        "final_answer": None,
        "error": None,
    }
    result = await synthesizer_node(state)
    assert result["execution_status"] == "completed"
    assert result["final_answer"] == "The answer is 1250."
    assert "<think>" not in result["final_answer"]


@pytest.mark.asyncio
async def test_memory_saver_thread_isolation():
    """Verify MemorySaver checkpointer maintains conversation context per thread and isolates distinct threads."""
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)

    # Thread 1: User A establishes conversation context
    config_thread_1 = {"configurable": {"thread_id": "session-user-a"}}
    state_turn_1: AgentState = {
        "messages": [HumanMessage(content="Hello assistant")],
        "user_id": "user-a",
        "conversation_id": "session-user-a",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "idle",
        "intermediate_results": {},
        "final_answer": None,
        "error": None,
    }

    # Simulate checkpoint update
    await graph.aupdate_state(config_thread_1, state_turn_1)
    snapshot_1 = await graph.aget_state(config_thread_1)
    assert snapshot_1.values["conversation_id"] == "session-user-a"
    assert len(snapshot_1.values["messages"]) == 1

    # Thread 2: User B session is completely isolated
    config_thread_2 = {"configurable": {"thread_id": "session-user-b"}}
    snapshot_2 = await graph.aget_state(config_thread_2)
    # Thread 2 should have no prior state in checkpointer
    assert not snapshot_2.values

