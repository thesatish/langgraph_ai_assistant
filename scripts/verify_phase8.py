"""End-to-End Verification Script for Phase 8: Multi-Agent Architecture.

Demonstrates:
1. Hierarchical Supervisor routing and task delegation.
2. Collaboration between 4 specialized agents:
   - Research Agent (Web searches, public information gathering)
   - Document Agent (PDF document RAG retrieval with citations)
   - Data Analyst Agent (Calculations, statistics, Python operations)
   - Writer Agent (Executive report generation combining all sources)
3. State sharing, inter-agent communication, and result aggregation.
4. Comprehensive delegation audit trail capturing every agent's contribution.
5. Integration with structured output and iteration guardrails.
"""

import asyncio
import json
import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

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


def print_banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def print_section(text: str) -> None:
    print(f"\n--- {text} ---")


async def main() -> None:
    print_banner("LANGGRAPH RESEARCH ASSISTANT - PHASE 8 VERIFICATION\nFeature: Multi-Agent Architecture (Hierarchical Supervisor)")

    multi_agent_svc = get_multi_agent_service()

    # -------------------------------------------------------------
    # 1. Verify Supervisor Delegation Logic
    # -------------------------------------------------------------
    print_section("1. Supervisor Agent Routing & Delegation Logic")

    # Case A: Initial inquiry needing web discovery
    state_init: MultiAgentState = {
        "messages": [HumanMessage(content="Recent developments in Topological Quantum Computing")],
        "user_id": "lead-physicist",
        "conversation_id": "thread-multi-01",
        "uploaded_document_ids": [],
        "topic": "Recent developments in Topological Quantum Computing",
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
    decision_a = _heuristic_fallback_decision(state_init)
    print(f" [✓] Initial State -> Delegated to: '{decision_a.next_agent}' | Directive: '{decision_a.task_directive[:60]}...'")
    assert decision_a.next_agent == "research_agent"

    # Case B: Document search required
    state_doc = dict(state_init)
    state_doc["uploaded_document_ids"] = ["doc-majorana-101"]
    state_doc["research_findings"] = "External literature identified."
    decision_b = _heuristic_fallback_decision(state_doc)
    print(f" [✓] PDF Uploaded -> Delegated to: '{decision_b.next_agent}' | Directive: '{decision_b.task_directive[:60]}...'")
    assert decision_b.next_agent == "document_agent"

    # Case C: Analytical calculations requested
    state_calc = dict(state_init)
    state_calc["topic"] = "Calculate error mitigation percentage and gate overhead"
    state_calc["research_findings"] = "Background verified."
    decision_c = _heuristic_fallback_decision(state_calc)
    print(f" [✓] Calculations Needed -> Delegated to: '{decision_c.next_agent}' | Directive: '{decision_c.task_directive[:60]}...'")
    assert decision_c.next_agent == "data_analyst_agent"

    # Case D: All findings gathered -> Writer
    state_full = dict(state_init)
    state_full["research_findings"] = "Web literature findings collected."
    state_full["document_findings"] = "Internal PDF extracts cited [Page 7]."
    state_full["analysis_findings"] = "Fidelity calculated at 99.85%."
    decision_d = _heuristic_fallback_decision(state_full)
    print(f" [✓] Intelligence Gathered -> Delegated to: '{decision_d.next_agent}' | Directive: '{decision_d.task_directive[:60]}...'")
    assert decision_d.next_agent == "writer_agent"

    # Case E: Writer completed -> FINISH
    state_fin = dict(state_full)
    state_fin["writer_output"] = "# Final Comprehensive Research Report\n..."
    decision_e = _heuristic_fallback_decision(state_fin)
    print(f" [✓] Report Drafted -> Workflow Status: '{decision_e.next_agent}'")
    assert decision_e.next_agent == "FINISH"
    print("PASS: Supervisor delegation rules validated across all operational scenarios.")

    # -------------------------------------------------------------
    # 2. Specialized Worker Agent Executions
    # -------------------------------------------------------------
    print_section("2. Specialized Worker Agent Executions")

    # Research Agent
    mock_llm_res = MagicMock()
    mock_llm_res.bind_tools.return_value = mock_llm_res
    mock_llm_res.ainvoke = AsyncMock(
        return_value=AIMessage(content="[Research Findings] Discovered recent 2025 breakthroughs in non-Abelian anyon braiding.")
    )
    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_res):
        out_res = await research_agent_node(state_init)
        print(f" [✓] Research Agent Output: {out_res['research_findings'][:65]}...")
        assert "non-Abelian anyon braiding" in out_res["research_findings"]

    # Document Agent
    mock_llm_doc = MagicMock()
    mock_llm_doc.bind_tools.return_value = mock_llm_doc
    mock_llm_doc.ainvoke = AsyncMock(
        return_value=AIMessage(content="[Document Findings] Page 12 of topological_hardware.pdf cites Majorana zero mode coherence of 42us.")
    )
    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_doc):
        out_doc = await document_agent_node(state_init)
        print(f" [✓] Document Agent Output: {out_doc['document_findings'][:65]}...")
        assert "Majorana zero mode coherence" in out_doc["document_findings"]

    # Data Analyst Agent
    mock_llm_analyst = MagicMock()
    mock_llm_analyst.bind_tools.return_value = mock_llm_analyst
    mock_llm_analyst.ainvoke = AsyncMock(
        return_value=AIMessage(content="[Analysis Findings] Executed Python simulation: Gate fidelity = 99.85%, Threshold improvement = 2.4x.")
    )
    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_analyst):
        out_analyst = await data_analyst_agent_node(state_init)
        print(f" [✓] Data Analyst Output: {out_analyst['analysis_findings'][:65]}...")
        assert "Gate fidelity = 99.85%" in out_analyst["analysis_findings"]

    # Writer Agent
    mock_llm_writer = MagicMock()
    mock_llm_writer.bind_tools.return_value = mock_llm_writer
    mock_llm_writer.ainvoke = AsyncMock(
        return_value=AIMessage(content=(
            "# Executive Research Report: Topological Quantum Systems\n\n"
            "## Executive Summary\nBreakthroughs in non-Abelian anyon braiding have unlocked high-fidelity topological gates.\n\n"
            "## Key Findings\n- Grounded in page 12 of topological_hardware.pdf with 42us coherence.\n"
            "- Gate fidelity confirmed at 99.85% with 2.4x threshold margin.\n\n"
            "## Strategic Conclusions\nTopological protection effectively eliminates local error channels."
        ))
    )
    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_writer):
        state_writer_input = dict(state_init)
        state_writer_input["research_findings"] = out_res["research_findings"]
        state_writer_input["document_findings"] = out_doc["document_findings"]
        state_writer_input["analysis_findings"] = out_analyst["analysis_findings"]
        out_writer = await writer_agent_node(state_writer_input)
        print(f" [✓] Writer Agent Output Header: {out_writer['writer_output'][:56]}...")
        assert "# Executive Research Report" in out_writer["writer_output"]
        assert out_writer["final_answer"] == out_writer["writer_output"]

    print("PASS: All 4 specialized agents executed their designated roles successfully.")

    # -------------------------------------------------------------
    # 3. End-to-End Multi-Agent Pipeline Execution
    # -------------------------------------------------------------
    print_section("3. Full Multi-Agent Pipeline Orchestration")
    checkpointer = MemorySaver()
    graph = create_multi_agent_graph(checkpointer=checkpointer)

    # Coordinated simulation turns
    supervisor_res_d = json.dumps({
        "next_agent": "research_agent",
        "task_directive": "Retrieve latest publications on Majorana bound states.",
        "reasoning": "Starting with external discovery.",
    })
    supervisor_doc_d = json.dumps({
        "next_agent": "document_agent",
        "task_directive": "Extract hardware specifications from uploaded documents.",
        "reasoning": "Need internal document verification.",
    })
    supervisor_analyst_d = json.dumps({
        "next_agent": "data_analyst_agent",
        "task_directive": "Perform statistical fidelity calculations.",
        "reasoning": "Need quantitative confirmation.",
    })
    supervisor_writer_d = json.dumps({
        "next_agent": "writer_agent",
        "task_directive": "Synthesize all specialist findings into final report.",
        "reasoning": "Intelligence complete.",
    })
    supervisor_finish_d = json.dumps({
        "next_agent": "FINISH",
        "task_directive": "Complete.",
        "reasoning": "Report compiled.",
    })

    mock_llm_pipeline = MagicMock()
    mock_llm_pipeline.bind_tools.return_value = mock_llm_pipeline
    mock_llm_pipeline.with_structured_output.side_effect = Exception("Fallback")
    mock_llm_pipeline.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(content=supervisor_res_d),  # Supervisor -> Research
            AIMessage(content="[Research Agent] 2025 papers confirm zero-bias conductance peaks."),
            AIMessage(content=supervisor_doc_d),  # Supervisor -> Document
            AIMessage(content="[Document Agent] Page 18: Nanowire lattice operating temperature is 20mK."),
            AIMessage(content=supervisor_analyst_d),  # Supervisor -> Analyst
            AIMessage(content="[Data Analyst Agent] Operating temperature margin: 20mK gives 10x safety factor."),
            AIMessage(content=supervisor_writer_d),  # Supervisor -> Writer
            AIMessage(content=(
                "# Comprehensive Multi-Agent Intelligence Brief\n\n"
                "### Summary of Findings\n"
                "External literature confirms zero-bias conductance peaks, while internal specs confirm 20mK lattice operation.\n\n"
                "### Analytical Conclusions\nA 10x safety factor ensures zero quasi-particle poisoning."
            )),
            AIMessage(content=supervisor_finish_d),  # Supervisor -> FINISH
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_pipeline):
        thread_id = "thread-multi-e2e-verification"
        config = {"configurable": {"thread_id": thread_id}}

        initial_state: MultiAgentState = {
            "messages": [HumanMessage(content="Investigate Nanowire Topological Superconductors")],
            "user_id": "lead-architect",
            "conversation_id": thread_id,
            "uploaded_document_ids": ["doc-superconductor-001"],
            "topic": "Investigate Nanowire Topological Superconductors",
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

        print("Executing hierarchical multi-agent workflow...")
        final_state = await graph.ainvoke(initial_state, config=config)

        # Output verification
        assert final_state["final_answer"] is not None
        assert "# Comprehensive Multi-Agent Intelligence Brief" in final_state["final_answer"]
        print("\nFinal Compiled Report from Writer Agent:")
        print(final_state["final_answer"])

        # Audit trail verification
        delegation_trail = final_state["delegation_history"]
        print(f"\nDelegation Trail (Captured {len(delegation_trail)} specialist contributions):")
        for idx, contrib in enumerate(delegation_trail, 1):
            print(f" [{idx}] Specialist: {contrib['agent']:<18} | Task: {contrib['task_directive'][:45]}... | Summary: {contrib['summary_output'][:45]}...")

        participating_agents = [c["agent"] for c in delegation_trail]
        assert "research_agent" in participating_agents
        assert "document_agent" in participating_agents
        assert "data_analyst_agent" in participating_agents
        assert "writer_agent" in participating_agents

        # Structured response verification
        assert final_state["structured_response"] is not None
        print(f"\n [✓] Emitted Pydantic structured_response with confidence: {final_state['structured_response'].get('confidence')}")

    print_banner("ALL PHASE 8 VERIFICATION CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(main())

