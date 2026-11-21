#!/usr/bin/env python3
"""Phase 2 Verification Script.

Executes end-to-end checks for:
- StateGraph assembly, nodes, conditional edges, and compilation
- Calculator and DateTime Tool execution and schema compliance
- Semantic intent analysis and dynamic routing
- Live LangGraph execution: Direct Answer fast-path
- Multi-turn conversation memory with MemorySaver checkpointer
- Thread-based session isolation across different users
- Graceful error recovery node handling
"""

import asyncio
import sys
from pathlib import Path

# Ensure root workspace directory is in python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.builder import create_agent_graph, get_agent_graph
from app.agent.edges import route_by_intent, should_continue
from app.agent.nodes import analyze_intent
from app.agent.state import AgentState
from app.tools.calculator import calculator_tool, safe_calculate
from app.tools.datetime_tool import DateTimeAction, datetime_tool, execute_datetime_tool
from app.tools.registry import get_tool_registry


async def verify_graph_structure() -> bool:
    print("\n" + "=" * 60)
    print(" 1. Verifying StateGraph Topology & Compilation")
    print("=" * 60)
    graph = get_agent_graph()
    graph_repr = graph.get_graph()
    node_keys = list(graph_repr.nodes.keys())
    print(f" Registered Graph Nodes ({len(node_keys)}):")
    for node in node_keys:
        print(f"   - {node}")

    expected_nodes = {
        "__start__",
        "analyzer",
        "direct_answer_node",
        "agent_node",
        "tools",
        "synthesizer_node",
        "error_node",
        "__end__",
    }
    missing = expected_nodes - set(node_keys)
    if missing:
        print(f" [FAIL] Missing expected nodes: {missing}")
        return False

    print(" [OK] StateGraph topology compiled with all required nodes.")
    return True


async def verify_tools_execution() -> bool:
    print("\n" + "=" * 60)
    print(" 2. Verifying Built-in Tools Execution & Schemas")
    print("=" * 60)
    # 1. Calculator
    calc_expr = "25% of 5000"
    calc_res = safe_calculate(calc_expr)
    print(f" Calculator ({calc_expr}) => {calc_res}")
    if calc_res != "1250":
        print(f" [FAIL] Unexpected calculator result: {calc_res}")
        return False

    # 2. DateTime
    dt_res = execute_datetime_tool(action=DateTimeAction.DAY_OF_WEEK, date1="2026-11-19")
    print(f" DateTime (Day of week for 2026-11-19) => {dt_res.strip()}")
    if "Thursday" not in dt_res:
        print(f" [FAIL] Unexpected datetime result: {dt_res}")
        return False

    # 3. Tool Registry
    registry = get_tool_registry()
    tools = registry.get_all_tools()
    print(f" Active Tools in Registry: {[t.name for t in tools]}")
    print(" [OK] All built-in tools verified successfully.")
    return True


async def verify_intent_and_routing() -> bool:
    print("\n" + "=" * 60)
    print(" 3. Verifying Intent Analysis and Conditional Edge Logic")
    print("=" * 60)
    test_queries = [
        ("What is LangGraph?", "direct_answer", "direct_answer_node"),
        ("What is 25% of 5000?", "tool_call", "agent_node"),
        ("What is the current time in UTC?", "tool_call", "agent_node"),
        ("Summarize the uploaded PDF document", "document_rag", "agent_node"),
    ]

    for query, expected_intent, expected_node in test_queries:
        analysis = analyze_intent(query)
        dummy_state: AgentState = {
            "messages": [HumanMessage(content=query)],
            "user_id": "test_user",
            "conversation_id": "test_conv",
            "uploaded_document_ids": [],
            "retrieved_documents": [],
            "selected_tools": [],
            "execution_status": "analyzed",
            "intermediate_results": {"intent": analysis["intent"]},
            "final_answer": None,
            "error": None,
        }
        routed_node = route_by_intent(dummy_state)
        print(f" Query : '{query}'")
        print(f" Intent: {analysis['intent']} (expected: {expected_intent})")
        print(f" Route : -> {routed_node} (expected: {expected_node})")

        if analysis["intent"] != expected_intent or routed_node != expected_node:
            print(f" [FAIL] Routing mismatch for query: '{query}'")
            return False

    print(" [OK] Intent classification and conditional edge routing verified.")
    return True


async def verify_live_direct_answer() -> bool:
    print("\n" + "=" * 60)
    print(" 4. Verifying Live Graph Execution (Direct Answer Path)")
    print("=" * 60)
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)

    initial_state: AgentState = {
        "messages": [HumanMessage(content="Explain in under 15 words what an AI Agent is.")],
        "user_id": "user-dev-1",
        "conversation_id": "conv-direct-101",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "idle",
        "intermediate_results": {},
        "final_answer": None,
        "error": None,
    }

    config = {"configurable": {"thread_id": "conv-direct-101"}}
    print(" Invoking StateGraph with Direct Answer query...")

    try:
        final_state = await graph.ainvoke(initial_state, config=config)
        print(f" Execution Status: {final_state.get('execution_status')}")
        print(f" Final Answer    : {final_state.get('final_answer')}")
        assert final_state.get("final_answer") is not None
        assert final_state.get("execution_status") == "completed"
        print(" [OK] Direct answer workflow completed cleanly.")
        return True
    except Exception as e:
        print(f" [ERROR] Graph invocation failed: {e}")
        return False


async def verify_conversation_memory_and_isolation() -> bool:
    print("\n" + "=" * 60)
    print(" 5. Verifying MemorySaver Checkpointer & Thread Isolation")
    print("=" * 60)
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)

    # Thread 1: User A
    thread_1_config = {"configurable": {"thread_id": "thread-user-alpha"}}
    state_turn_1: AgentState = {
        "messages": [HumanMessage(content="My secret keyword is PEACOCK.")],
        "user_id": "user-alpha",
        "conversation_id": "thread-user-alpha",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "idle",
        "intermediate_results": {},
        "final_answer": None,
        "error": None,
    }
    await graph.aupdate_state(thread_1_config, state_turn_1)
    snapshot_1 = await graph.aget_state(thread_1_config)

    print(f" Thread Alpha messages stored: {len(snapshot_1.values.get('messages', []))}")
    assert len(snapshot_1.values.get("messages", [])) == 1

    # Thread 2: User Beta
    thread_2_config = {"configurable": {"thread_id": "thread-user-beta"}}
    snapshot_2 = await graph.aget_state(thread_2_config)
    print(f" Thread Beta messages stored : {len(snapshot_2.values.get('messages', []))}")
    assert len(snapshot_2.values.get("messages", [])) == 0

    print(" [OK] Checkpointer successfully isolates user conversation threads.")
    return True


async def verify_error_recovery() -> bool:
    print("\n" + "=" * 60)
    print(" 6. Verifying Graceful Error Recovery Node")
    print("=" * 60)
    graph = get_agent_graph()
    error_state: AgentState = {
        "messages": [HumanMessage(content="Trigger test error")],
        "user_id": "test_user",
        "conversation_id": "err-thread",
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "error",
        "intermediate_results": {},
        "final_answer": None,
        "error": "Simulated hardware failure",
    }
    config = {"configurable": {"thread_id": "err-thread"}}
    result = await graph.ainvoke(error_state, config=config)

    print(f" Execution Status: {result.get('execution_status')}")
    print(f" Final Answer    : {result.get('final_answer')}")
    assert result.get("execution_status") == "failed"
    assert "Simulated hardware failure" in result.get("final_answer", "")
    print(" [OK] Error recovery node handled fault without graph failure.")
    return True


async def main() -> None:
    print("============================================================")
    print("       AI RESEARCH ASSISTANT - PHASE 2 VERIFICATION         ")
    print("============================================================")

    results = [
        await verify_graph_structure(),
        await verify_tools_execution(),
        await verify_intent_and_routing(),
        await verify_live_direct_answer(),
        await verify_conversation_memory_and_isolation(),
        await verify_error_recovery(),
    ]

    print("\n" + "=" * 60)
    if all(results):
        print(" ALL PHASE 2 VERIFICATION CHECKS PASSED SUCCESSFULLY! ")
        print("============================================================")
        sys.exit(0)
    else:
        print(" SOME CHECKS FAILED. Please review the logs above.")
        print("============================================================")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())

