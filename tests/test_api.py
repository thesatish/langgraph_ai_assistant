"""Comprehensive unit and integration tests for FastAPI REST API endpoints."""

import io
from unittest.mock import AsyncMock, MagicMock
import pymupdf
import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from app.api.dependencies import (
    get_compiled_graph,
    init_api_databases,
)
from app.hitl.service import get_hitl_service
from app.main import app
from app.multi_agent.schemas import AgentContribution, MultiAgentWorkflowResult
from app.multi_agent.service import get_multi_agent_service
from app.streaming.service import get_streaming_service

client = TestClient(app)


@pytest.fixture(autouse=True)
def setup_databases():
    """Ensure database tables exist before each test."""
    init_api_databases()


def create_sample_pdf_bytes(text: str = "LangGraph is a framework for stateful multi-agent workflows.") -> bytes:
    """Helper creating a minimal valid in-memory PDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_health_endpoints():
    """Test /health and /api/health endpoints."""
    resp1 = client.get("/health")
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert "status" in data1
    assert "version" in data1
    assert "timestamp" in data1

    resp2 = client.get("/api/health")
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["status"] == data1["status"]


def test_web_ui_endpoints():
    """Test / and /ui endpoints return the single page web application."""
    resp1 = client.get("/")
    assert resp1.status_code == 200
    assert "AI Research Assistant" in resp1.text
    assert "<!DOCTYPE html>" in resp1.text

    resp2 = client.get("/ui")
    assert resp2.status_code == 200
    assert "AI Research Assistant" in resp2.text


def test_auth_workflow():
    """Test user registration, duplicate checks, login, and profile retrieval."""
    test_username = "researcher_test_99"
    test_email = "researcher99@lab.local"
    test_password = "SecretPassword123!"

    # 1. Register new user
    reg_resp = client.post(
        "/api/auth/register",
        json={
            "username": test_username,
            "email": test_email,
            "password": test_password,
            "full_name": "Test Researcher",
        },
    )
    assert reg_resp.status_code in (201, 400)
    if reg_resp.status_code == 201:
        reg_data = reg_resp.json()
        assert reg_data["username"] == test_username
        assert "access_token" in reg_data
        token = reg_data["access_token"]
    else:
        token = None

    # 2. Prevent duplicate registration
    dup_resp = client.post(
        "/api/auth/register",
        json={
            "username": test_username,
            "email": test_email,
            "password": test_password,
        },
    )
    assert dup_resp.status_code == 400

    # 3. Successful Login
    login_resp = client.post(
        "/api/auth/login",
        json={"username": test_username, "password": test_password},
    )
    assert login_resp.status_code == 200
    login_data = login_resp.json()
    token = login_data["access_token"]
    assert token.startswith("tok_")

    # 4. Failed Login
    bad_login = client.post(
        "/api/auth/login",
        json={"username": test_username, "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401

    # 5. Fetch Profile with Bearer token
    profile_resp = client.get(
        "/api/auth/profile",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert profile_resp.status_code == 200
    prof_data = profile_resp.json()
    assert prof_data["username"] == test_username


def test_document_lifecycle():
    """Test PDF upload, document listing, details inspection, and deletion."""
    pdf_bytes = create_sample_pdf_bytes(
        "Transformers use self-attention mechanisms to compute representations in O(n^2) complexity."
    )
    filename = "test_attention_paper.pdf"

    # 1. Upload PDF
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": (filename, io.BytesIO(pdf_bytes), "application/pdf")},
        headers={"X-User-ID": "doc_tester_user"},
    )
    assert upload_resp.status_code == 201
    upload_data = upload_resp.json()
    doc_id = upload_data["document_id"]
    assert upload_data["filename"] == filename
    assert upload_data["total_chunks"] >= 1
    assert upload_data["total_pages"] == 1

    # 2. List documents
    list_resp = client.get(
        "/api/documents",
        headers={"X-User-ID": "doc_tester_user"},
    )
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["total"] >= 1
    matched = [d for d in list_data["documents"] if d["document_id"] == doc_id]
    assert len(matched) == 1

    # 3. Get document details
    detail_resp = client.get(
        f"/api/documents/{doc_id}",
        headers={"X-User-ID": "doc_tester_user"},
    )
    assert detail_resp.status_code == 200
    detail_data = detail_resp.json()
    assert detail_data["document_id"] == doc_id
    assert detail_data["filename"] == filename

    # 4. Delete document
    del_resp = client.delete(
        f"/api/documents/{doc_id}",
        headers={"X-User-ID": "doc_tester_user"},
    )
    assert del_resp.status_code == 200
    del_data = del_resp.json()
    assert del_data["success"] is True

    # 5. Verify deletion
    verify_resp = client.get(f"/api/documents/{doc_id}")
    assert verify_resp.status_code == 404


def test_telemetry_metrics_endpoint():
    """Test /api/telemetry/metrics endpoint."""
    resp = client.get(
        "/api/telemetry/metrics",
        headers={"X-User-ID": "telemetry_tester"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "prompt_tokens" in data
    assert "completion_tokens" in data
    assert "total_tokens" in data
    assert "estimated_cost_usd" in data
    assert "rate_limit_remaining" in data
    assert data["rate_limit_remaining"] >= 0


def test_evaluation_benchmark_endpoint():
    """Test /api/eval/benchmark endpoint."""
    resp = client.post(
        "/api/eval/benchmark",
        json={"dataset_name": "research_rag_benchmark"},
        headers={"X-User-ID": "eval_tester"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["benchmark_name"] == "research_rag_benchmark"
    assert data["total_samples"] == 4
    assert "metrics" in data
    assert "retrieval_relevance" in data["metrics"]
    assert "report_markdown" in data


def test_chat_non_streaming():
    """Test /api/chat non-streaming endpoint with mocked graph."""
    mock_final_state = {
        "messages": [
            HumanMessage(content="Calculate 25% of 5000"),
            AIMessage(content="25% of 5,000 is 1,250."),
        ],
        "synthesized_response": "25% of 5,000 is 1,250.",
        "citations": [],
        "intent": "tool_call",
        "pending_sensitive_action": None,
    }

    mock_graph = MagicMock()
    mock_graph.ainvoke = AsyncMock(return_value=mock_final_state)
    app.dependency_overrides[get_compiled_graph] = lambda: mock_graph
    try:
        resp = client.post(
            "/api/chat",
            json={"message": "Calculate 25% of 5000", "thread_id": "test_thread_calc"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["thread_id"] == "test_thread_calc"
        assert "1,250" in data["response"]
        assert data["intent"] == "tool_call"
    finally:
        app.dependency_overrides.pop(get_compiled_graph, None)


def test_chat_streaming():
    """Test /api/chat/stream SSE endpoint."""
    async def mock_event_stream(*args, **kwargs):
        yield "event: reasoning_status\ndata: {\"status\": \"Analyzing...\"}\n\n"
        yield "event: token\ndata: {\"token\": \"Hello \"}\n\n"
        yield "event: token\ndata: {\"token\": \"World!\"}\n\n"
        yield "event: done\ndata: [DONE]\n\n"

    mock_svc = MagicMock()
    mock_svc.create_workflow_streaming_response.return_value = StreamingResponse(
        mock_event_stream(),
        media_type="text/event-stream",
    )
    app.dependency_overrides[get_streaming_service] = lambda: mock_svc
    try:
        resp = client.post(
            "/api/chat/stream",
            json={"message": "Hello streaming", "thread_id": "test_stream_thread"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body_text = resp.text
        assert "event: reasoning_status" in body_text
        assert "event: token" in body_text
        assert "event: done" in body_text
    finally:
        app.dependency_overrides.pop(get_streaming_service, None)


def test_chat_history_endpoint():
    """Test /api/chat/history/{thread_id} endpoint."""
    resp = client.get("/api/chat/history/test_history_empty")
    assert resp.status_code == 200
    data = resp.json()
    assert data["thread_id"] == "test_history_empty"
    assert isinstance(data["messages"], list)


def test_multi_agent_research_endpoint():
    """Test /api/multi-agent/research endpoint with mocked workflow."""
    mock_result = MultiAgentWorkflowResult(
        topic="Topological Quantum Computing",
        final_report="# Topological Quantum Computing Report\nMajorana zero modes provide hardware protection.",
        delegation_trail=[
            AgentContribution(
                agent="research_agent",
                task_directive="Survey recent literature",
                summary_output="Found key experimental evidence",
                tools_used=["web_search"],
            )
        ],
        total_iterations=2,
    )

    mock_svc = MagicMock()
    mock_svc.run_workflow = AsyncMock(return_value=mock_result)
    app.dependency_overrides[get_multi_agent_service] = lambda: mock_svc
    try:
        resp = client.post(
            "/api/multi-agent/research",
            json={"topic": "Topological Quantum Computing"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["topic"] == "Topological Quantum Computing"
        assert "Majorana zero modes" in data["final_report"]
        assert len(data["contributions"]) == 1
        assert data["contributions"][0]["agent"] == "research_agent"
    finally:
        app.dependency_overrides.pop(get_multi_agent_service, None)


def test_hitl_resume_when_no_pending_interrupt():
    """Test /api/chat/resume fails gracefully when no interrupt exists."""
    resp = client.post(
        "/api/chat/resume",
        json={"thread_id": "non_existent_interrupt_thread", "approved": True},
    )
    assert resp.status_code == 400
    assert "no pending action" in resp.json()["detail"].lower()
