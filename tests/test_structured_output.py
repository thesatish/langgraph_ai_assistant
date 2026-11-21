"""Unit and integration tests for Feature 7: Structured Output and Schema-Based Responses."""

import json
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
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


def test_agent_response_schema_validation():
    """Verify validation, default values, and confidence interval clamping."""
    # 1. Standard valid response
    resp = AgentResponse(
        answer="Topological insulators possess conducting boundary states.",
        intent="direct_answer",
        tools_used=["calculator"],
        sources=[{"document_name": "condensed_matter.pdf", "page_number": 4}],
        confidence=0.92,
        requires_human_approval=False,
    )
    assert resp.confidence == 0.92
    assert resp.tools_used == ["calculator"]
    assert len(resp.sources) == 1

    # 2. Confidence clamping (exceeding 1.0 or below 0.0)
    resp_high = AgentResponse(
        answer="High confidence test",
        intent="direct_answer",
        confidence=1.5,
    )
    assert resp_high.confidence == 1.0

    resp_low = AgentResponse(
        answer="Low confidence test",
        intent="direct_answer",
        confidence=-0.4,
    )
    assert resp_low.confidence == 0.0

    # 3. JSON serialization roundtrip
    serialized = resp.model_dump_json()
    deserialized = AgentResponse.model_validate_json(serialized)
    assert deserialized.answer == resp.answer
    assert deserialized.intent == resp.intent


def test_research_report_schema_validation():
    """Verify ResearchReport schema construction and constraints."""
    report = ResearchReport(
        title="Topological Quantum Error Correction",
        executive_summary="Surface codes provide threshold error correction for quantum memories.",
        key_findings=[
            "Surface code threshold reaches 1% under depolarizing noise.",
            "Toric code topological degeneracy protects logical qubits.",
        ],
        methodology="Numerical Monte Carlo simulations on square lattices.",
        limitations="Only considers uncorrelated local Pauli noise models.",
        sources=[{"document_name": "kitaev_2003.pdf", "page_number": 1}],
        confidence_score=0.95,
    )
    assert len(report.key_findings) == 2
    assert report.confidence_score == 0.95
    assert report.methodology is not None


def test_fact_extraction_schema():
    """Verify FactExtractionResult with discrete FactItem instances."""
    facts = FactExtractionResult(
        facts=[
            FactItem(
                statement="Majorana bound states exhibit non-Abelian exchange statistics.",
                entity="Majorana bound states",
                verified=True,
                source="Alicea_2012.pdf",
            )
        ],
        entities_mentioned=["Majorana bound states", "Kitaev wire"],
        temporal_references=["2012", "recent experiments"],
        overall_confidence=0.94,
    )
    assert len(facts.facts) == 1
    assert facts.facts[0].entity == "Majorana bound states"
    assert facts.overall_confidence == 0.94


def test_json_cleaner_and_parser():
    """Test JSON cleaning from markdown fences, surrounding text, and trailing commas."""
    # 1. Clean markdown code fence
    text_fence = '```json\n{"answer": "Test answer", "confidence": 0.85}\n```'
    data, err = parse_loose_json(text_fence)
    assert err is None
    assert data["answer"] == "Test answer"
    assert data["confidence"] == 0.85

    # 2. Text with preamble and trailing comma
    text_messy = (
        'Here is the analysis you requested:\n'
        '```json\n'
        '{\n'
        '  "answer": "Calculated value is 42",\n'
        '  "tools_used": ["calculator", ],\n'
        '  "confidence": 0.99,\n'
        '}\n'
        '```\n'
        'Let me know if you need anything else!'
    )
    data_messy, err_messy = parse_loose_json(text_messy)
    assert err_messy is None
    assert data_messy["answer"] == "Calculated value is 42"
    assert data_messy["tools_used"] == ["calculator"]
    assert data_messy["confidence"] == 0.99

    # 3. Raw text without fences
    text_bare = '{"answer": "Bare JSON", "intent": "direct_answer"}'
    data_bare, err_bare = parse_loose_json(text_bare)
    assert err_bare is None
    assert data_bare["answer"] == "Bare JSON"

    # 4. Invalid non-JSON text
    data_inv, err_inv = parse_loose_json("This is purely conversational with no JSON.")
    assert data_inv is None
    assert err_inv is not None


def test_structured_extractor_validation_and_errors():
    """Test extractor validation errors and schema type checking."""
    extractor = get_structured_extractor()

    # Valid schema extraction
    valid_text = json.dumps({
        "answer": "LangGraph is stateful.",
        "intent": "direct_answer",
        "confidence": 0.9,
    })
    resp = extractor.parse_to_schema(AgentResponse, valid_text)
    assert isinstance(resp, AgentResponse)
    assert resp.answer == "LangGraph is stateful."

    # Missing required field or invalid type raises StructuredOutputError
    invalid_json = json.dumps({"intent": "direct_answer"})  # missing answer
    with pytest.raises(StructuredOutputError):
        extractor.parse_to_schema(AgentResponse, invalid_json)

    # Malformed non-JSON raises StructuredOutputError
    with pytest.raises(StructuredOutputError):
        extractor.parse_to_schema(AgentResponse, "Not JSON at all")


def test_structured_extractor_fallback():
    """Verify that extract_with_fallback returns a valid model even on corrupted input."""
    extractor = get_structured_extractor()
    fallback_data = {
        "answer": "Recovered from corrupted response.",
        "intent": "direct_answer",
        "confidence": 0.5,
    }

    # Corrupted text
    resp = extractor.extract_with_fallback(
        schema=AgentResponse,
        raw_text="Corrupted { broken json: 123 ",
        fallback_data=fallback_data,
    )
    assert isinstance(resp, AgentResponse)
    assert resp.answer == "Recovered from corrupted response."
    assert resp.confidence == 0.5


@pytest.mark.asyncio
async def test_structured_extractor_llm_repair_loop():
    """Verify that the self-correction repair loop prompts the LLM to fix invalid JSON."""
    extractor = get_structured_extractor()

    mock_llm = MagicMock()
    # First invocation fails with invalid JSON, second succeeds with valid schema
    mock_llm.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(content="I'm thinking... {answer: invalid_unquoted_json"),
            AIMessage(content=json.dumps({
                "title": "Quantum Error Correction",
                "executive_summary": "Fault tolerance overview.",
                "key_findings": ["Point 1", "Point 2"],
                "confidence_score": 0.91,
            })),
        ]
    )
    # Simulate that native with_structured_output is bypassed
    mock_llm.with_structured_output.side_effect = Exception("Not supported in mock")

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm):
        result = await extractor.extract_with_llm(
            schema=ResearchReport,
            prompt="Generate report on Quantum Error Correction",
            max_retries=2,
        )

        assert isinstance(result, ResearchReport)
        assert result.title == "Quantum Error Correction"
        assert len(result.key_findings) == 2
        # Verify that 2 turns were made (1 failure + 1 repair)
        assert mock_llm.ainvoke.call_count == 2


def test_structured_service_build_agent_response():
    """Verify automated extraction of AgentResponse from LangGraph AgentState."""
    service = get_structured_output_service()

    # Create mock AgentState with retrieved chunks and inline citation
    state: AgentState = {
        "messages": [
            HumanMessage(content="What does page 4 say about topological gates?"),
            AIMessage(
                content="Topological braidings form gates [Source: topological_matter.pdf, Page: 4]."
            ),
        ],
        "user_id": "physicist-1",
        "conversation_id": "thread-struct-001",
        "uploaded_document_ids": ["doc-101"],
        "retrieved_documents": [
            {
                "content": "Braiding of non-Abelian anyons produces unitary quantum gates.",
                "metadata": {"source": "topological_matter.pdf", "page": 4},
                "score": 0.93,
            }
        ],
        "selected_tools": ["document_search"],
        "execution_status": "completed",
        "intermediate_results": {"intent": "document_rag"},
        "pending_approval": None,
        "final_answer": "Topological braidings form gates [Source: topological_matter.pdf, Page: 4].",
        "structured_response": None,
        "error": None,
    }

    agent_resp = service.build_agent_response(state)

    assert isinstance(agent_resp, AgentResponse)
    assert agent_resp.intent == "document_rag"
    assert agent_resp.tools_used == ["document_search"]
    assert agent_resp.confidence >= 0.85
    assert not agent_resp.requires_human_approval

    # Verify citation extraction
    assert len(agent_resp.sources) >= 1
    first_source = agent_resp.sources[0]
    assert first_source["document_name"] == "topological_matter.pdf"
    assert first_source["page_number"] == 4


@pytest.mark.asyncio
async def test_langgraph_agent_structured_response_integration():
    """Verify that LangGraph Agent generates structured_response alongside final_answer."""
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.ainvoke = AsyncMock(
        return_value=AIMessage(content="The square root of 144 is 12.")
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm):
        thread_id = "thread-structured-graph-test"
        config = {"configurable": {"thread_id": thread_id}}

        state_input: AgentState = {
            "messages": [HumanMessage(content="What is the square root of 144?")],
            "user_id": "math-student",
            "conversation_id": thread_id,
            "uploaded_document_ids": [],
            "retrieved_documents": [],
            "selected_tools": [],
            "execution_status": "init",
            "intermediate_results": {},
            "pending_approval": None,
            "final_answer": None,
            "structured_response": None,
            "error": None,
        }

        result = await graph.ainvoke(state_input, config=config)

        # Verify final_answer and structured_response exist
        assert result["final_answer"] == "The square root of 144 is 12."
        assert result["structured_response"] is not None

        # Validate against AgentResponse schema
        struct = AgentResponse.model_validate(result["structured_response"])
        assert struct.answer == "The square root of 144 is 12."
        assert struct.confidence >= 0.8
        assert struct.execution_status == "completed"
        assert struct.conversation_id == thread_id

