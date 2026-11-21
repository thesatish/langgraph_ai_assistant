"""End-to-End Verification Script for Phase 7: Structured Output and Schema-Based Responses.

Demonstrates:
1. Pydantic schema validation for AgentResponse, ResearchReport, and FactExtractionResult.
2. Resilient JSON extraction from markdown code fences and messy LLM text.
3. Self-correcting repair loop when LLM generates schema violations.
4. Fallback recovery preventing unhandled crashes on invalid outputs.
5. Automated generation and embedding of AgentResponse into LangGraph AgentState.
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

from app.agent.builder import create_agent_graph
from app.agent.state import AgentState
from app.structured.cleaner import extract_json_string, parse_loose_json
from app.structured.extractor import (
    StructuredExtractor,
    StructuredOutputError,
    get_structured_extractor,
)
from app.structured.schemas import (
    AgentResponse,
    FactExtractionResult,
    FactItem,
    ResearchReport,
    SourceCitation,
)
from app.structured.service import get_structured_output_service


def print_banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def print_section(text: str) -> None:
    print(f"\n--- {text} ---")


async def main() -> None:
    print_banner("LANGGRAPH RESEARCH ASSISTANT - PHASE 7 VERIFICATION\nFeature: Structured Output (Pydantic, JSON & Schemas)")

    extractor = get_structured_extractor()
    service = get_structured_output_service()

    # -------------------------------------------------------------
    # 1. Pydantic Schemas Validation & Type Safety
    # -------------------------------------------------------------
    print_section("1. Pydantic Schemas Validation & Constraints")

    # AgentResponse
    resp = AgentResponse(
        answer="Topological braidings of Majorana zero modes implement non-Abelian quantum gates.",
        intent="document_rag",
        tools_used=["document_search"],
        sources=[
            {
                "document_name": "topological_quantum.pdf",
                "page_number": 7,
                "snippet": "Majorana zero modes realize non-Abelian exchange statistics.",
                "score": 0.94,
            }
        ],
        confidence=0.96,
        requires_human_approval=False,
    )
    print(f" [✓] Validated AgentResponse: Answer length={len(resp.answer)} | Tools={resp.tools_used} | Confidence={resp.confidence}")
    assert resp.confidence == 0.96
    assert len(resp.sources) == 1

    # Confidence Interval Clamping
    resp_clamped = AgentResponse(
        answer="Clamped confidence test",
        confidence=2.5,
    )
    assert resp_clamped.confidence == 1.0
    print(f" [✓] Confidence clamping: 2.5 clamped to {resp_clamped.confidence}")

    # ResearchReport
    report = ResearchReport(
        title="Fault-Tolerant Quantum Computation",
        executive_summary="Overview of surface code thresholds and braiding operations.",
        key_findings=[
            "Surface code threshold reaches 1% with phenomenological noise.",
            "Lattice surgery enables universal gate synthesis.",
        ],
        methodology="Numerical Monte Carlo simulations.",
        limitations="Thermal noise unmodeled.",
        sources=[{"document_name": "fowler_2012.pdf", "page_number": 12}],
        confidence_score=0.92,
    )
    print(f" [✓] Validated ResearchReport: Title='{report.title}' | Key findings={len(report.key_findings)}")

    # FactExtractionResult
    facts = FactExtractionResult(
        facts=[
            FactItem(
                statement="Qwen3 4B achieves high inference speed on local devices.",
                entity="Qwen3",
                verified=True,
            )
        ],
        entities_mentioned=["Qwen3", "Ollama"],
        temporal_references=["2025", "current release"],
        overall_confidence=0.95,
    )
    print(f" [✓] Validated FactExtractionResult: Facts={len(facts.facts)} | Entities={facts.entities_mentioned}")
    print("PASS: Pydantic schemas validated with complete type safety.")

    # -------------------------------------------------------------
    # 2. Resilient JSON Cleaning & Code Block Stripping
    # -------------------------------------------------------------
    print_section("2. Resilient JSON Cleaning & Markdown Stripping")
    raw_dirty_markdown = (
        "Here is the synthesized structured response according to your specifications:\n\n"
        "```json\n"
        "{\n"
        '  "answer": "Calculated total is 1250 units.",\n'
        '  "intent": "tool_call",\n'
        '  "tools_used": ["calculator", ],\n'
        '  "sources": [],\n'
        '  "confidence": 0.98,\n'
        '  "requires_human_approval": false,\n'
        "}\n"
        "```\n\n"
        "Please let me know if you need more details."
    )

    cleaned_str = extract_json_string(raw_dirty_markdown)
    print("Extracted candidate string:")
    print(cleaned_str)

    data, err = parse_loose_json(raw_dirty_markdown)
    assert err is None, f"Parsing failed: {err}"
    assert data["answer"] == "Calculated total is 1250 units."
    assert data["tools_used"] == ["calculator"]
    print(f" [✓] Successfully stripped preamble, code fences, and repaired trailing commas: {data['answer']}")
    print("PASS: JSON sanitization handles malformed markdown robustly.")

    # -------------------------------------------------------------
    # 3. Self-Correcting LLM Repair Loop on Schema Violations
    # -------------------------------------------------------------
    print_section("3. Self-Correcting Repair Loop on Schema Violation")
    mock_llm_repair = MagicMock()
    # Turn 1 returns bad JSON (missing required 'title'), Turn 2 fixes it
    mock_llm_repair.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(content='{"executive_summary": "Missing title", "key_findings": ["Point 1"]}'),
            AIMessage(
                content=json.dumps({
                    "title": "Quantum Error Correction Strategy",
                    "executive_summary": "Fault tolerance overview with corrected schema.",
                    "key_findings": ["Point 1: Stabilizer codes", "Point 2: Topological braiding"],
                    "confidence_score": 0.95,
                })
            ),
        ]
    )
    mock_llm_repair.with_structured_output.side_effect = Exception("Fallback to explicit schema prompting")

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_repair):
        repaired_report = await extractor.extract_with_llm(
            schema=ResearchReport,
            prompt="Generate QEC strategy report",
            max_retries=2,
        )
        assert isinstance(repaired_report, ResearchReport)
        assert repaired_report.title == "Quantum Error Correction Strategy"
        print(f" [✓] Successfully triggered repair turn and recovered: '{repaired_report.title}'")
        print(f" [✓] Key findings count: {len(repaired_report.key_findings)}")
        print("PASS: Self-correction repair loop verified.")

    # -------------------------------------------------------------
    # 4. Graceful Fallback Handling on Unrecoverable JSON
    # -------------------------------------------------------------
    print_section("4. Graceful Fallback on Damaged JSON")
    unrecoverable_text = "ERROR: Failed to allocate model memory. Internal error occurred."
    fallback_result = extractor.extract_with_fallback(
        schema=AgentResponse,
        raw_text=unrecoverable_text,
        fallback_data={"answer": unrecoverable_text, "confidence": 0.2, "intent": "error"},
    )
    assert isinstance(fallback_result, AgentResponse)
    assert fallback_result.confidence == 0.2
    assert "Internal error" in fallback_result.answer
    print(f" [✓] Fallback model generated safely without crash: answer='{fallback_result.answer[:40]}...'")
    print("PASS: Graceful fallback guarantees 100% operational reliability.")

    # -------------------------------------------------------------
    # 5. LangGraph State Integration & Structured Response
    # -------------------------------------------------------------
    print_section("5. LangGraph State Integration with Structured Output")
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)

    mock_llm_graph = MagicMock()
    mock_llm_graph.bind_tools.return_value = mock_llm_graph
    mock_llm_graph.ainvoke = AsyncMock(
        return_value=AIMessage(
            content="Topological quantum matter exhibits protected boundary currents [Source: topological_matter.pdf, Page: 4]."
        )
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_graph):
        thread_id = "verify-phase7-graph-thread"
        config = {"configurable": {"thread_id": thread_id}}

        state_input: AgentState = {
            "messages": [HumanMessage(content="What does page 4 say about topological matter?")],
            "user_id": "verified-physicist",
            "conversation_id": thread_id,
            "uploaded_document_ids": ["doc-topo-101"],
            "retrieved_documents": [
                {
                    "content": "Protected gapless boundary modes appear at the interface between topological and trivial states.",
                    "metadata": {"source": "topological_matter.pdf", "page": 4},
                    "score": 0.94,
                }
            ],
            "selected_tools": ["document_search"],
            "execution_status": "init",
            "intermediate_results": {"intent": "document_rag"},
            "pending_approval": None,
            "final_answer": None,
            "structured_response": None,
            "error": None,
        }

        print("Executing LangGraph agent turn...")
        result = await graph.ainvoke(state_input, config=config)

        # Verify structured_response in graph state
        assert result.get("structured_response") is not None
        struct_data = result["structured_response"]
        print("\nAgent Structured Response (JSON Serialized):")
        print(json.dumps(struct_data, indent=2))

        # Re-validate with Pydantic
        validated_struct = AgentResponse.model_validate(struct_data)
        assert validated_struct.intent == "document_rag"
        assert "document_search" in validated_struct.tools_used
        assert len(validated_struct.sources) >= 1
        assert validated_struct.sources[0]["document_name"] == "topological_matter.pdf"
        assert validated_struct.sources[0]["page_number"] == 4
        assert validated_struct.confidence >= 0.85
        assert validated_struct.execution_status == "completed"

        print("\n [✓] Validated AgentResponse extracted from graph state:")
        print(f"     - Answer: {validated_struct.answer}")
        print(f"     - Intent: {validated_struct.intent}")
        print(f"     - Tools Used: {validated_struct.tools_used}")
        print(f"     - Grounded Citations: {validated_struct.sources}")
        print(f"     - Confidence: {validated_struct.confidence}")
        print(f"     - Human Approval Flag: {validated_struct.requires_human_approval}")
        print("PASS: LangGraph Agent seamlessly delivers type-safe structured responses.")

    print_banner("ALL PHASE 7 VERIFICATION CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(main())

