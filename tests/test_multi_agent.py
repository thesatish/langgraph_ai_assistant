"""Unit and integration tests for Feature 8: Multi-Agent Architecture."""

import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.multi_agent.agents import (
    data_analyst_agent_node,
    document_agent_node,
    research_agent_node,
    writer_agent_node,
)
from app.multi_agent.graph import create_multi_agent_graph, route_supervisor
from app.multi_agent.schemas import (
    AgentContribution,
    AgentRole,
    MultiAgentWorkflowResult,
    SupervisorDecision,
)
from app.multi_agent.service import get_multi_agent_service
from app.multi_agent.state import MultiAgentState
from app.multi_agent.supervisor import _heuristic_fallback_decision, supervisor_node


def test_multi_agent_schemas():
    """Verify validation and serialization of multi-agent schemas."""
    # 1. Supervisor Decision
    dec = SupervisorDecision(
        next_agent=AgentRole.RESEARCH_AGENT.value,
        task_directive="Conduct targeted literature search on Majorana fermions.",
        reasoning="Initial discovery research required.",
    )
    assert dec.next_agent == "research_agent"
    assert "Majorana" in dec.task_directive

    # 2. Agent Contribution
    contrib = AgentContribution(
        agent=AgentRole.RESEARCH_AGENT.value,
        task_directive="Search arXiv for 2024 quantum error correction papers.",
        summary_output="Found 12 relevant preprints on surface code thresholds.",
        tools_used=["web_search"],
    )
    assert contrib.agent == "research_agent"
    assert contrib.tools_used == ["web_search"]
    assert contrib.timestamp is not None

    # 3. Workflow Result
    res = MultiAgentWorkflowResult(
        topic="Quantum Computing Trends",
        final_report="# Executive Report\nAll findings compiled.",
        delegation_trail=[contrib],
        total_iterations=3,
        research_summary="Found 12 preprints.",
    )
    assert res.total_iterations == 3
    assert len(res.delegation_trail) == 1


def test_supervisor_heuristic_routing():
    """Verify deterministic routing decisions based on state completeness."""
    # Scenario A: Initial state -> Research Agent
    state_init: MultiAgentState = {
        "messages": [HumanMessage(content="Overview of Topological Matter")],
        "user_id": "u1",
        "conversation_id": "c1",
        "uploaded_document_ids": [],
        "topic": "Overview of Topological Matter",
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
    dec_init = _heuristic_fallback_decision(state_init)
    assert dec_init.next_agent == "research_agent"

    # Scenario B: Documents present but not yet searched -> Document Agent
    state_docs = dict(state_init)
    state_docs["uploaded_document_ids"] = ["doc-101"]
    state_docs["research_findings"] = "Basic research done."
    dec_docs = _heuristic_fallback_decision(state_docs)
    assert dec_docs.next_agent == "document_agent"

    # Scenario C: Calculations requested -> Data Analyst Agent
    state_calc = dict(state_init)
    state_calc["topic"] = "Calculate 25% increase and project stats"
    state_calc["research_findings"] = "Done"
    dec_calc = _heuristic_fallback_decision(state_calc)
    assert dec_calc.next_agent == "data_analyst_agent"

    # Scenario D: All intelligence collected -> Writer Agent
    state_ready = dict(state_init)
    state_ready["research_findings"] = "External facts"
    state_ready["document_findings"] = "PDF excerpts"
    state_ready["analysis_findings"] = "Calculations"
    dec_ready = _heuristic_fallback_decision(state_ready)
    assert dec_ready.next_agent == "writer_agent"

    # Scenario E: Writer finished -> FINISH
    state_done = dict(state_ready)
    state_done["writer_output"] = "# Final Research Report"
    dec_finish = _heuristic_fallback_decision(state_done)
    assert dec_finish.next_agent == "FINISH"


@pytest.mark.asyncio
async def test_supervisor_node_decision():
    """Verify supervisor node produces structured delegation and updates state."""
    mock_llm = MagicMock()
    mock_llm.with_structured_output.side_effect = Exception("Fallback")
    mock_llm.ainvoke = AsyncMock(
        return_value=AIMessage(
            content=json.dumps({
                "next_agent": "research_agent",
                "task_directive": "Look up recent benchmark scores for Qwen3.",
                "reasoning": "Need verified external benchmarks.",
            })
        )
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm):
        state: MultiAgentState = {
            "messages": [HumanMessage(content="Evaluate Qwen3 performance")],
            "user_id": "u1",
            "conversation_id": "c1",
            "uploaded_document_ids": [],
            "topic": "Evaluate Qwen3 performance",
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

        update = await supervisor_node(state)
        assert update["next_agent"] == "research_agent"
        assert "Qwen3" in update["current_task"]
        assert update["iteration_count"] == 1


@pytest.mark.asyncio
async def test_specialized_worker_nodes():
    """Verify that Research, Document, Data Analyst, and Writer workers execute properly."""
    # 1. Research Agent Node
    mock_llm_res = MagicMock()
    mock_llm_res.bind_tools.return_value = mock_llm_res
    mock_llm_res.ainvoke = AsyncMock(
        return_value=AIMessage(content="External Web Findings: Quantum coherence record broken.")
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_res):
        state_r: MultiAgentState = {
            "messages": [],
            "user_id": "u1",
            "conversation_id": "c1",
            "uploaded_document_ids": [],
            "topic": "Quantum Coherence",
            "current_task": "Research latest quantum coherence records",
            "next_agent": "research_agent",
            "delegation_history": [],
            "research_findings": None,
            "document_findings": None,
            "analysis_findings": None,
            "writer_output": None,
            "final_answer": None,
            "structured_response": None,
            "iteration_count": 1,
            "error": None,
        }
        res_update = await research_agent_node(state_r)
        assert "Quantum coherence record broken" in res_update["research_findings"]
        assert len(res_update["delegation_history"]) == 1
        assert res_update["delegation_history"][0]["agent"] == "research_agent"

    # 2. Document Agent Node
    mock_llm_doc = MagicMock()
    mock_llm_doc.bind_tools.return_value = mock_llm_doc
    mock_llm_doc.ainvoke = AsyncMock(
        return_value=AIMessage(content="Document Passage: Section 4.2 states fidelity is 99.8%.")
    )
    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_doc):
        doc_update = await document_agent_node(state_r)
        assert "fidelity is 99.8%" in doc_update["document_findings"]
        assert doc_update["delegation_history"][0]["agent"] == "document_agent"

    # 3. Data Analyst Agent Node
    mock_llm_analyst = MagicMock()
    mock_llm_analyst.bind_tools.return_value = mock_llm_analyst
    mock_llm_analyst.ainvoke = AsyncMock(
        return_value=AIMessage(content="Analysis: Mean fidelity calculated as 99.82% (+0.4% improvement).")
    )
    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_analyst):
        analyst_update = await data_analyst_agent_node(state_r)
        assert "99.82%" in analyst_update["analysis_findings"]
        assert analyst_update["delegation_history"][0]["agent"] == "data_analyst_agent"

    # 4. Writer Agent Node
    mock_llm_writer = MagicMock()
    mock_llm_writer.bind_tools.return_value = mock_llm_writer
    mock_llm_writer.ainvoke = AsyncMock(
        return_value=AIMessage(content="# Executive Report\nAll findings consolidated into full report.")
    )
    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_writer):
        state_w = dict(state_r)
        state_w["research_findings"] = "Research findings"
        state_w["document_findings"] = "Doc findings"
        state_w["analysis_findings"] = "Analysis findings"
        writer_update = await writer_agent_node(state_w)
        assert "# Executive Report" in writer_update["writer_output"]
        assert writer_update["final_answer"] == writer_update["writer_output"]


def test_route_supervisor_logic():
    """Verify conditional routing edge from supervisor to specialists."""
    assert route_supervisor({"next_agent": "research_agent"}) == "research_agent"
    assert route_supervisor({"next_agent": "document_agent"}) == "document_agent"
    assert route_supervisor({"next_agent": "data_analyst_agent"}) == "data_analyst_agent"
    assert route_supervisor({"next_agent": "writer_agent"}) == "writer_agent"
    assert route_supervisor({"next_agent": "FINISH"}) == "synthesizer"
    assert route_supervisor({"next_agent": "unknown"}) == "synthesizer"


@pytest.mark.asyncio
async def test_end_to_end_multi_agent_pipeline():
    """Verify complete multi-agent execution with supervisor delegation and writer synthesis."""
    checkpointer = MemorySaver()
    graph = create_multi_agent_graph(checkpointer=checkpointer)

    # Mock responses for the sequence:
    # 1. Supervisor Turn 1 -> Research Agent
    # 2. Research Agent executes
    # 3. Supervisor Turn 2 -> Data Analyst
    # 4. Data Analyst executes
    # 5. Supervisor Turn 3 -> Writer Agent
    # 6. Writer Agent synthesizes report
    # 7. Supervisor Turn 4 -> FINISH

    supervisor_d1 = json.dumps({
        "next_agent": "research_agent",
        "task_directive": "Perform web search on topological qubits.",
        "reasoning": "Starting with baseline research.",
    })
    supervisor_d2 = json.dumps({
        "next_agent": "data_analyst_agent",
        "task_directive": "Calculate gate fidelity statistics.",
        "reasoning": "Need quantitative calculations.",
    })
    supervisor_d3 = json.dumps({
        "next_agent": "writer_agent",
        "task_directive": "Draft final research report.",
        "reasoning": "All intelligence gathered.",
    })
    supervisor_d4 = json.dumps({
        "next_agent": "FINISH",
        "task_directive": "Finalized.",
        "reasoning": "Report complete.",
    })

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.with_structured_output.side_effect = Exception("Fallback")
    mock_llm.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(content=supervisor_d1),  # Supervisor -> research
            AIMessage(content="Research Agent: Found 5 papers on braiding."),  # Research Agent
            AIMessage(content=supervisor_d2),  # Supervisor -> analyst
            AIMessage(content="Analyst Agent: Calculated error rate is 1e-4."),  # Analyst Agent
            AIMessage(content=supervisor_d3),  # Supervisor -> writer
            AIMessage(content="# Full Report\nTopological qubits show 1e-4 error rate."),  # Writer Agent
            AIMessage(content=supervisor_d4),  # Supervisor -> FINISH
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm):
        thread_id = "test-multi-agent-pipeline-thread"
        config = {"configurable": {"thread_id": thread_id}}

        initial_state: MultiAgentState = {
            "messages": [HumanMessage(content="Comprehensive report on Topological Qubits")],
            "user_id": "test-researcher",
            "conversation_id": thread_id,
            "uploaded_document_ids": [],
            "topic": "Comprehensive report on Topological Qubits",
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

        final_result = await graph.ainvoke(initial_state, config=config)

        # Assertions
        assert final_result["final_answer"] is not None
        assert "# Full Report" in final_result["final_answer"]
        assert final_result["research_findings"] is not None
        assert final_result["analysis_findings"] is not None
        assert final_result["structured_response"] is not None

        # Verify delegation history audit
        history = final_result["delegation_history"]
        assert len(history) >= 3
        contributing_agents = [c["agent"] for c in history]
        assert "research_agent" in contributing_agents
        assert "data_analyst_agent" in contributing_agents
        assert "writer_agent" in contributing_agents


@pytest.mark.asyncio
async def test_iteration_guardrail_prevents_infinite_loop():
    """Verify that hitting the iteration limit safely routes to writer or termination."""
    state_max: MultiAgentState = {
        "messages": [HumanMessage(content="Loop test")],
        "user_id": "u1",
        "conversation_id": "c1",
        "uploaded_document_ids": [],
        "topic": "Loop test",
        "current_task": None,
        "next_agent": "supervisor",
        "delegation_history": [],
        "research_findings": "Some findings",
        "document_findings": None,
        "analysis_findings": None,
        "writer_output": None,
        "final_answer": None,
        "structured_response": None,
        "iteration_count": 5,  # at max limit
        "error": None,
    }

    # Should force writer agent to finalize with existing findings
    res = await supervisor_node(state_max)
    assert res["next_agent"] in ("writer_agent", "FINISH")

