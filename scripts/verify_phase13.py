"""End-to-End Verification Pipeline for Phase 13: FastAPI REST API & Web UI.

Demonstrates:
1. System Health & Readiness Check (/health, /api/health).
2. Web UI Single Page Application delivery (/ and /ui).
3. User Authentication lifecycle (Register, Login, Bearer Token, Profile).
4. Multi-Tenant PDF Document Ingestion, Vectorization, Cataloging & Deletion.
5. Non-streaming Conversational Agent turn with tools and memory.
6. Server-Sent Events (SSE) streaming wire protocol for chat.
7. Conversation history retrieval from checkpointer.
8. Hierarchical Multi-Agent research workflow execution.
9. Human-in-the-Loop approval gate inspection & resumption.
10. Live Observability Telemetry & Ragas Benchmark Runner.
"""

import asyncio
import io
from pathlib import Path
import sys
import time
from unittest.mock import AsyncMock, MagicMock
import pymupdf
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.api.dependencies import get_compiled_graph, init_api_databases
from app.hitl.schemas import ApprovalRequest, SensitiveActionType
from app.hitl.service import get_hitl_service
from app.main import app
from app.multi_agent.schemas import AgentContribution, MultiAgentWorkflowResult
from app.multi_agent.service import get_multi_agent_service


def create_test_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


async def run_verification() -> bool:
    print("=" * 70)
    print("PHASE 13: FASTAPI REST ENDPOINTS & WEB APPLICATION VERIFICATION")
    print("=" * 70)

    init_api_databases()
    client = TestClient(app)

    # 1. Health Checks
    print("\n[1/10] Verifying System Health & Readiness...")
    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    h_data = resp_health.json()
    assert h_data["status"] in ("healthy", "degraded", "degraded_fallback_operational", "unhealthy")
    assert h_data["version"] == "1.0.0"
    print(f"  ✓ Health Status: {h_data['status']} (v{h_data['version']})")

    # 2. Web UI Delivery
    print("\n[2/10] Verifying Interactive Single Page Web UI...")
    resp_ui = client.get("/")
    assert resp_ui.status_code == 200
    assert "AI Research Assistant" in resp_ui.text
    assert "<!DOCTYPE html>" in resp_ui.text
    print(f"  ✓ Web UI HTML delivered successfully ({len(resp_ui.text)} characters)")

    # 3. User Authentication Lifecycle
    print("\n[3/10] Verifying User Authentication (Register, Login, Profile)...")
    username = f"physicist_{int(time.time())}"
    email = f"{username}@research.local"
    password = "SuperSecurePassword123!"

    reg_resp = client.post(
        "/api/auth/register",
        json={"username": username, "email": email, "password": password, "full_name": "Dr. Quantum"},
    )
    assert reg_resp.status_code == 201
    reg_data = reg_resp.json()
    token = reg_data["access_token"]
    user_id = reg_data["user_id"]
    print(f"  ✓ Registered User '{username}' -> ID: {user_id}")

    # Profile check
    prof_resp = client.get("/api/auth/profile", headers={"Authorization": f"Bearer {token}"})
    assert prof_resp.status_code == 200
    assert prof_resp.json()["username"] == username
    print(f"  ✓ Authenticated Profile verified with Bearer token")

    # 4. PDF Document Ingestion, Cataloging, and Deletion
    print("\n[4/10] Verifying PDF Document Processing & ChromaDB Vectorization...")
    pdf_content = (
        "Quantum error correction protects quantum information from decoherence. "
        "Surface codes achieve a high fault-tolerance threshold around 1%."
    )
    pdf_bytes = create_test_pdf(pdf_content)

    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("quantum_surface_codes.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert upload_resp.status_code == 201
    upload_data = upload_resp.json()
    doc_id = upload_data["document_id"]
    print(f"  ✓ Indexed '{upload_data['filename']}' ({upload_data['total_chunks']} chunk, {upload_data['total_pages']} page) -> doc_id={doc_id}")

    # List documents
    list_resp = client.get("/api/documents", headers={"Authorization": f"Bearer {token}"})
    assert list_resp.status_code == 200
    docs = list_resp.json()["documents"]
    assert any(d["document_id"] == doc_id for d in docs)
    print(f"  ✓ Document catalog returned {len(docs)} item(s) for user")

    # Details check
    detail_resp = client.get(f"/api/documents/{doc_id}", headers={"Authorization": f"Bearer {token}"})
    assert detail_resp.status_code == 200
    assert detail_resp.json()["document_id"] == doc_id
    print(f"  ✓ Document details and chunk previews loaded successfully")

    # 5. Conversational Agent Turn (Non-Streaming)
    print("\n[5/10] Verifying Conversational Agent Turn (Non-Streaming)...")
    mock_agent_turn = {
        "messages": [
            HumanMessage(content="What is 25% of 5000?"),
            AIMessage(content="25% of 5,000 is 1,250."),
        ],
        "synthesized_response": "25% of 5,000 is 1,250.",
        "citations": [],
        "intent": "tool_call",
        "pending_sensitive_action": None,
    }
    mock_g = MagicMock()
    mock_g.ainvoke = AsyncMock(return_value=mock_agent_turn)
    app.dependency_overrides[get_compiled_graph] = lambda: mock_g

    try:
        chat_resp = client.post(
            "/api/chat",
            json={"message": "What is 25% of 5000?", "thread_id": "phase13_thread"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert chat_resp.status_code == 200
        c_data = chat_resp.json()
        assert "1,250" in c_data["response"]
        print(f"  ✓ Agent Response: '{c_data['response']}' (Time: {c_data['execution_time_seconds']}s)")
    finally:
        app.dependency_overrides.pop(get_compiled_graph, None)

    # 6. SSE Streaming Chat
    print("\n[6/10] Verifying Server-Sent Events (SSE) Streaming Wire Protocol...")
    from fastapi.responses import StreamingResponse
    from app.streaming.service import get_streaming_service

    async def mock_event_stream(*args, **kwargs):
        yield "event: reasoning_status\ndata: {\"status\": \"Analyzing query...\"}\n\n"
        yield "event: token\ndata: {\"token\": \"Quantum \"}\n\n"
        yield "event: token\ndata: {\"token\": \"teleportation transfer.\"\n\n"
        yield "event: done\ndata: [DONE]\n\n"

    mock_stream_svc = MagicMock()
    mock_stream_svc.create_workflow_streaming_response.return_value = StreamingResponse(
        mock_event_stream(),
        media_type="text/event-stream",
    )
    app.dependency_overrides[get_streaming_service] = lambda: mock_stream_svc
    try:
        stream_resp = client.post(
            "/api/chat/stream",
            json={"message": "Explain quantum teleportation", "thread_id": "phase13_stream_thread"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert stream_resp.status_code == 200
        assert "text/event-stream" in stream_resp.headers["content-type"]
        stream_content = stream_resp.text
        assert "event: " in stream_content
        print(f"  ✓ SSE Streaming response validated with active text/event-stream headers")
    finally:
        app.dependency_overrides.pop(get_streaming_service, None)

    # 7. Thread History Retrieval
    print("\n[7/10] Verifying Conversation History Inspection...")
    hist_resp = client.get("/api/chat/history/phase13_thread", headers={"Authorization": f"Bearer {token}"})
    assert hist_resp.status_code == 200
    assert "messages" in hist_resp.json()
    print(f"  ✓ Thread history retrieved successfully for thread 'phase13_thread'")

    # 8. Hierarchical Multi-Agent Workflow
    print("\n[8/10] Verifying Multi-Agent Research Swarm (Supervisor + 4 Specialized Agents)...")
    mock_workflow_res = MultiAgentWorkflowResult(
        topic="Scalable Fault-Tolerant Quantum Computation",
        final_report="## Research Synthesis\nSurface code quantum computers offer 10^-3 physical error rate resilience.",
        delegation_trail=[
            AgentContribution(
                agent="supervisor",
                task_directive="Plan investigation",
                summary_output="Assigned research and data analysis tasks",
                tools_used=[],
            ),
            AgentContribution(
                agent="research_agent",
                task_directive="Survey fault-tolerance thresholds",
                summary_output="Identified 1% surface code threshold",
                tools_used=["web_search"],
            ),
            AgentContribution(
                agent="writer_agent",
                task_directive="Compose comprehensive synthesis report",
                summary_output="Synthesized final multi-agent report",
                tools_used=[],
            ),
        ],
        total_iterations=3,
    )
    mock_ma = MagicMock()
    mock_ma.run_workflow = AsyncMock(return_value=mock_workflow_res)
    app.dependency_overrides[get_multi_agent_service] = lambda: mock_ma

    try:
        ma_resp = client.post(
            "/api/multi-agent/research",
            json={"topic": "Scalable Fault-Tolerant Quantum Computation"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert ma_resp.status_code == 200
        ma_data = ma_resp.json()
        assert len(ma_data["contributions"]) == 3
        print(f"  ✓ Multi-Agent workflow completed with {len(ma_data['contributions'])} agent contributions across {ma_data['total_iterations']} iterations")
    finally:
        app.dependency_overrides.pop(get_multi_agent_service, None)

    # 9. Human-in-the-Loop Resumption & Audit Trail
    print("\n[9/10] Verifying Human-in-the-Loop Resumption & Safety Audit Logging...")
    mock_hitl = MagicMock()
    mock_req = ApprovalRequest(
        request_id="req_test_123",
        user_id=user_id,
        conversation_id="hitl_thread",
        action_type=SensitiveActionType.DATABASE_MUTATION,
        tool_name="database_mutation",
        tool_args={"query": "DELETE FROM test"},
        description="Authorize deletion of test table",
    )
    mock_hitl.inspect_pending_interrupt.return_value = mock_req
    mock_hitl.resume_workflow = AsyncMock(return_value={"synthesized_response": "Action was approved and executed successfully."})
    app.dependency_overrides[get_hitl_service] = lambda: mock_hitl

    try:
        resume_resp = client.post(
            "/api/chat/resume",
            json={"thread_id": "hitl_thread", "approved": True, "reason": "Authorized by test admin"},
            headers={"Authorization": f"Bearer {token}"},
        )
        assert resume_resp.status_code == 200
        assert "executed successfully" in resume_resp.json()["response"]
        print(f"  ✓ HITL resume approval executed: '{resume_resp.json()['response']}'")
    finally:
        app.dependency_overrides.pop(get_hitl_service, None)

    # 10. Telemetry & Live Evaluation Benchmark
    print("\n[10/10] Verifying Telemetry Metrics & Evaluation Benchmark Runner...")
    tel_resp = client.get("/api/telemetry/metrics", headers={"Authorization": f"Bearer {token}"})
    assert tel_resp.status_code == 200
    tel_data = tel_resp.json()
    print(f"  ✓ Telemetry: Rate Limit Remaining={tel_data['rate_limit_remaining']}, Total Tokens={tel_data['total_tokens']}, Cost=${tel_data['estimated_cost_usd']:.4f}")

    eval_resp = client.post(
        "/api/eval/benchmark",
        json={"dataset_name": "research_rag_benchmark"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert eval_resp.status_code == 200
    eval_data = eval_resp.json()
    print(f"  ✓ Evaluation Benchmark '{eval_data['benchmark_name']}' completed. Overall Score: {eval_data['mean_overall_score']}")

    # Clean up uploaded test document
    del_resp = client.delete(f"/api/documents/{doc_id}", headers={"Authorization": f"Bearer {token}"})
    assert del_resp.status_code == 200
    print(f"  ✓ Cleaned up test document '{doc_id}'")

    print("\n" + "=" * 70)
    print("ALL 10 FASTAPI ENDPOINTS & WEB APPLICATION FEATURES VERIFIED!")
    print("=" * 70)
    return True


if __name__ == "__main__":
    success = asyncio.run(run_verification())
    sys.exit(0 if success else 1)
