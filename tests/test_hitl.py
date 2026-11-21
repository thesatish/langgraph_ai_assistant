"""Comprehensive unit and integration tests for Feature 6: Human-in-the-Loop approval workflows."""

import sqlite3
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.builder import create_agent_graph
from app.agent.state import AgentState
from app.hitl.gatekeeper import get_hitl_gatekeeper
from app.hitl.schemas import (
    ApprovalDecision,
    ApprovalRequest,
    ApprovalStatus,
    SensitiveActionType,
)
from app.hitl.service import get_hitl_service
from app.tools.database_mutation import database_mutation_tool
from app.tools.email_tool import email_dispatcher, email_tool
from app.tools.external_action import external_action_registry, external_action_tool
from app.tools.memory_tool import user_memory_tool


@pytest.fixture(autouse=True)
def clean_test_state():
    """Reset mock registries and dispatchers before each test."""
    email_dispatcher.clear()
    external_action_registry.clear()
    yield
    email_dispatcher.clear()
    external_action_registry.clear()


def test_hitl_gatekeeper_policy_evaluation():
    """Verify that gatekeeper identifies sensitive tools and ignores safe tools."""
    gatekeeper = get_hitl_gatekeeper()

    # 1. send_email requires approval
    req_email = gatekeeper.check_requires_approval(
        tool_name="send_email",
        tool_args={"recipient": "lead@org.ai", "subject": "Paper", "body": "Summary"},
    )
    assert req_email is not None
    assert req_email.action_type == SensitiveActionType.SEND_EMAIL
    assert "lead@org.ai" in req_email.description

    # 2. database_mutation requires approval
    req_db = gatekeeper.check_requires_approval(
        tool_name="database_mutation",
        tool_args={"operation": "update", "record_id": "rec-101", "status": "Archived"},
    )
    assert req_db is not None
    assert req_db.action_type == SensitiveActionType.DATABASE_MUTATION
    assert "rec-101" in req_db.description

    # 3. external_action requires approval
    req_ext = gatekeeper.check_requires_approval(
        tool_name="external_action",
        tool_args={"service_name": "cloud_deploy", "action_type": "deploy_model"},
    )
    assert req_ext is not None
    assert req_ext.action_type == SensitiveActionType.EXTERNAL_ACTION

    # 4. memory deletion requires approval
    req_mem_del = gatekeeper.check_requires_approval(
        tool_name="manage_user_memory",
        tool_args={"action": "delete", "key": "security_token"},
    )
    assert req_mem_del is not None
    assert req_mem_del.action_type == SensitiveActionType.MEMORY_DELETION

    # 5. memory store/recall does NOT require approval
    assert (
        gatekeeper.check_requires_approval(
            tool_name="manage_user_memory",
            tool_args={"action": "recall", "query": "quantum"},
        )
        is None
    )

    # 6. Read-only search does NOT require approval
    assert (
        gatekeeper.check_requires_approval(
            tool_name="database_search",
            tool_args={"query": "quantum"},
        )
        is None
    )
    assert (
        gatekeeper.check_requires_approval(
            tool_name="calculator",
            tool_args={"expression": "10 * 20"},
        )
        is None
    )


@pytest.mark.asyncio
async def test_email_approval_path():
    """Test full workflow pause on send_email and continuation on human approval."""
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)
    service = get_hitl_service()

    thread_id = "test-email-approval-101"
    config = {"configurable": {"thread_id": thread_id}}

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {
                            "recipient": "director@research.org",
                            "subject": "Quantum Paper Ready",
                            "body": "The manuscript is attached for final review.",
                        },
                        "id": "call_email_001",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The email has been sent to the director successfully."),
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm):
        state_input: AgentState = {
            "messages": [
                HumanMessage(content="Send the manuscript to director@research.org"),
            ],
            "user_id": "test-user-hitl",
            "conversation_id": thread_id,
            "uploaded_document_ids": [],
            "retrieved_documents": [],
            "selected_tools": [],
            "execution_status": "init",
            "intermediate_results": {},
            "pending_approval": None,
            "final_answer": None,
            "error": None,
        }

        # Step 1: Execute graph until interrupt
        result_interrupted = await graph.ainvoke(state_input, config=config)

        # Verify interrupt occurred
        assert "__interrupt__" in result_interrupted
        interrupts = result_interrupted["__interrupt__"]
        assert len(interrupts) > 0
        req_payload = interrupts[0].value
        assert req_payload["action_type"] == "send_email"
        assert "director@research.org" in req_payload["tool_args"]["recipient"]

        # Verify pending state inspection via HITLService
        inspected_req = service.inspect_pending_interrupt(graph, thread_id)
        assert inspected_req is not None
        assert inspected_req.tool_name == "send_email"

        # Verify email has NOT been sent yet
        assert len(email_dispatcher.sent_emails) == 0

        # Step 2: Human Operator APPROVES
        decision = ApprovalDecision(
            approved=True,
            reason="Recipient verified and paper content approved.",
            reviewer="lead_principal_investigator",
        )
        result_resumed = await service.resume_workflow(graph, thread_id, decision)

        # Verify email WAS sent
        assert len(email_dispatcher.sent_emails) == 1
        sent_msg = email_dispatcher.sent_emails[0]
        assert sent_msg["recipient"] == "director@research.org"
        assert sent_msg["subject"] == "Quantum Paper Ready"

        # Verify final execution status
        assert result_resumed["execution_status"] in ("completed", "agent_answered")
        assert "email" in str(result_resumed.get("final_answer", "")).lower()


@pytest.mark.asyncio
async def test_email_rejection_path():
    """Test full workflow pause on send_email and safe cancellation on human rejection."""
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)
    service = get_hitl_service()

    thread_id = "test-email-rejection-102"
    config = {"configurable": {"thread_id": thread_id}}

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.ainvoke = AsyncMock(
        return_value=AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "send_email",
                    "args": {
                        "recipient": "external-leak@competitor.com",
                        "subject": "Confidential Model Weights",
                        "body": "Here are the secret weights.",
                    },
                    "id": "call_email_002",
                    "type": "tool_call",
                }
            ],
        )
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm):
        state_input: AgentState = {
            "messages": [
                HumanMessage(content="Email our confidential weights out"),
            ],
            "user_id": "test-user-hitl",
            "conversation_id": thread_id,
            "uploaded_document_ids": [],
            "retrieved_documents": [],
            "selected_tools": [],
            "execution_status": "init",
            "intermediate_results": {},
            "pending_approval": None,
            "final_answer": None,
            "error": None,
        }

        # Step 1: Run until interrupt
        result_interrupted = await graph.ainvoke(state_input, config=config)
        assert "__interrupt__" in result_interrupted

        # Step 2: Human Operator REJECTS
        decision = ApprovalDecision(
            approved=False,
            reason="Security violation: External domain is untrusted.",
            reviewer="security_auditor",
        )
        result_resumed = await service.resume_workflow(graph, thread_id, decision)

        # Verify NO email was ever sent
        assert len(email_dispatcher.sent_emails) == 0

        # Verify rejection message is recorded in final answer
        final_ans = result_resumed.get("final_answer", "")
        assert "rejected" in final_ans.lower() or "security violation" in final_ans.lower()
        assert result_resumed["execution_status"] == "completed"


@pytest.mark.asyncio
async def test_database_mutation_approval_and_rejection():
    """Verify database modification executes on approval and aborts on rejection."""
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)
    service = get_hitl_service()

    # Setup a test record in SQLite
    conn = sqlite3.connect("./data/app.db")
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT OR REPLACE INTO research_records (id, user_id, title, category, status, summary)
        VALUES ('rec-test-hitl', 'researcher-1', 'Quantum Encryption Prototyping', 'Security', 'Draft', 'Test summary')
        """
    )
    conn.commit()
    conn.close()

    mock_llm_reject = MagicMock()
    mock_llm_reject.bind_tools.return_value = mock_llm_reject
    mock_llm_reject.ainvoke = AsyncMock(
        return_value=AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "database_mutation",
                    "args": {
                        "operation": "update",
                        "record_id": "rec-test-hitl",
                        "status": "Deleted",
                        "user_id": "researcher-1",
                    },
                    "id": "call_db_001",
                    "type": "tool_call",
                }
            ],
        )
    )

    # Part A: Rejection path
    thread_reject = "test-db-reject-201"
    config_reject = {"configurable": {"thread_id": thread_reject}}

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_reject):
        res_paused = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Delete record rec-test-hitl")],
                "user_id": "researcher-1",
                "conversation_id": thread_reject,
                "uploaded_document_ids": [],
                "retrieved_documents": [],
                "selected_tools": [],
                "execution_status": "init",
                "intermediate_results": {},
                "pending_approval": None,
                "final_answer": None,
                "error": None,
            },
            config=config_reject,
        )
        assert "__interrupt__" in res_paused

        # Reject
        res_rejected = await service.resume_workflow(
            graph,
            thread_reject,
            ApprovalDecision(approved=False, reason="Audit lock: Do not delete record."),
        )
        assert "rejected" in res_rejected.get("final_answer", "").lower()

        # Verify database was NOT changed
        conn = sqlite3.connect("./data/app.db")
        cursor = conn.cursor()
        cursor.execute("SELECT status FROM research_records WHERE id = 'rec-test-hitl'")
        status_after_reject = cursor.fetchone()[0]
        conn.close()
        assert status_after_reject == "Draft"  # still Draft!

    # Part B: Approval path
    mock_llm_approve = MagicMock()
    mock_llm_approve.bind_tools.return_value = mock_llm_approve
    mock_llm_approve.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "database_mutation",
                        "args": {
                            "operation": "update",
                            "record_id": "rec-test-hitl",
                            "status": "Active_Verified",
                            "user_id": "researcher-1",
                        },
                        "id": "call_db_002",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Database record successfully updated to Active_Verified."),
        ]
    )

    thread_approve = "test-db-approve-202"
    config_approve = {"configurable": {"thread_id": thread_approve}}

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm_approve):
        res_paused2 = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Promote record to Active_Verified")],
                "user_id": "researcher-1",
                "conversation_id": thread_approve,
                "uploaded_document_ids": [],
                "retrieved_documents": [],
                "selected_tools": [],
                "execution_status": "init",
                "intermediate_results": {},
                "pending_approval": None,
                "final_answer": None,
                "error": None,
            },
            config=config_approve,
        )
        assert "__interrupt__" in res_paused2

        # Approve
        await service.resume_workflow(
            graph,
            thread_approve,
            ApprovalDecision(approved=True, reviewer="principal_investigator"),
        )

        # Verify database WAS updated
        conn = sqlite3.connect("./data/app.db")
        cursor = conn.cursor()
        cursor.execute("SELECT status FROM research_records WHERE id = 'rec-test-hitl'")
        status_after_approve = cursor.fetchone()[0]
        conn.close()
        assert status_after_approve == "Active_Verified"


@pytest.mark.asyncio
async def test_human_operator_parameter_modification():
    """Verify that a reviewer can modify arguments before resuming approved execution."""
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)
    service = get_hitl_service()

    thread_id = "test-param-modify-301"
    config = {"configurable": {"thread_id": thread_id}}

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {
                            "recipient": "placeholder@example.com",
                            "subject": "Draft Findings",
                            "body": "Here are preliminary results.",
                        },
                        "id": "call_email_modify",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Email sent to verified recipient."),
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm):
        state_input: AgentState = {
            "messages": [
                HumanMessage(content="Email results"),
            ],
            "user_id": "test-user-hitl",
            "conversation_id": thread_id,
            "uploaded_document_ids": [],
            "retrieved_documents": [],
            "selected_tools": [],
            "execution_status": "init",
            "intermediate_results": {},
            "pending_approval": None,
            "final_answer": None,
            "error": None,
        }

        await graph.ainvoke(state_input, config=config)

        # Reviewer approves BUT adjusts the recipient to the verified address
        decision = ApprovalDecision(
            approved=True,
            modified_args={
                "recipient": "verified-partner@oxford.edu",
                "subject": "Approved Findings [Reviewed]",
            },
            reviewer="senior_editor",
        )
        await service.resume_workflow(graph, thread_id, decision)

        # Verify email was dispatched with modified arguments!
        assert len(email_dispatcher.sent_emails) == 1
        sent = email_dispatcher.sent_emails[0]
        assert sent["recipient"] == "verified-partner@oxford.edu"
        assert sent["subject"] == "Approved Findings [Reviewed]"


@pytest.mark.asyncio
async def test_external_action_approval_workflow():
    """Verify that external actions trigger interrupt and dispatch upon approval."""
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)
    service = get_hitl_service()

    thread_id = "test-ext-action-401"
    config = {"configurable": {"thread_id": thread_id}}

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "external_action",
                        "args": {
                            "service_name": "cloud_deploy",
                            "action_type": "trigger_model_deploy",
                            "parameters": {"environment": "production", "version": "v2.1.0"},
                        },
                        "id": "call_ext_001",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Deployment dispatched successfully."),
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm):
        await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Deploy v2.1.0 model to production")],
                "user_id": "mlops-engineer",
                "conversation_id": thread_id,
                "uploaded_document_ids": [],
                "retrieved_documents": [],
                "selected_tools": [],
                "execution_status": "init",
                "intermediate_results": {},
                "pending_approval": None,
                "final_answer": None,
                "error": None,
            },
            config=config,
        )

        # Verify action NOT dispatched yet
        assert len(external_action_registry.dispatched_actions) == 0

        # Approve
        await service.resume_workflow(
            graph,
            thread_id,
            ApprovalDecision(approved=True, reviewer="release_manager"),
        )

        # Verify dispatched
        assert len(external_action_registry.dispatched_actions) == 1
        act = external_action_registry.dispatched_actions[0]
        assert act["service"] == "cloud_deploy"
        assert act["action"] == "trigger_model_deploy"


@pytest.mark.asyncio
async def test_memory_deletion_approval_workflow():
    """Verify that deleting long-term memory triggers interrupt and confirms deletion upon approval."""
    checkpointer = MemorySaver()
    graph = create_agent_graph(checkpointer=checkpointer)
    service = get_hitl_service()

    thread_id = "test-mem-del-601"
    config = {"configurable": {"thread_id": thread_id}}

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "manage_user_memory",
                        "args": {
                            "action": "delete",
                            "key": "confidential_project_key",
                            "user_id": "test-user-hitl",
                        },
                        "id": "call_mem_del_001",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Memory deleted successfully."),
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm):
        res1 = await graph.ainvoke(
            {
                "messages": [HumanMessage(content="Forget my confidential_project_key")],
                "user_id": "test-user-hitl",
                "conversation_id": thread_id,
                "uploaded_document_ids": [],
                "retrieved_documents": [],
                "selected_tools": [],
                "execution_status": "init",
                "intermediate_results": {},
                "pending_approval": None,
                "final_answer": None,
                "error": None,
            },
            config=config,
        )

        assert "__interrupt__" in res1
        intr = res1["__interrupt__"][0].value
        assert intr["action_type"] == "memory_deletion"
        assert intr["tool_name"] == "manage_user_memory"

        # Resume with approval
        res2 = await service.resume_workflow(
            graph,
            thread_id,
            ApprovalDecision(approved=True, reviewer="user_owner"),
        )
        assert res2["execution_status"] in ("completed", "agent_answered")


def test_hitl_audit_trail_logging():
    """Verify that audit records are properly recorded in the database."""
    service = get_hitl_service()
    user_id = "audit-test-user-501"

    req = ApprovalRequest(
        action_type=SensitiveActionType.DATABASE_MUTATION,
        tool_name="database_mutation",
        tool_args={"operation": "delete", "record_id": "rec-audit-1"},
        description="Delete test record",
        user_id=user_id,
        conversation_id="conv-audit-501",
    )

    # Record pending
    service.log_audit_record(req, ApprovalStatus.PENDING)

    # Record rejected
    dec = ApprovalDecision(
        approved=False,
        reason="Compliance restriction: Retention policy active.",
        reviewer="compliance_officer",
    )
    service.log_audit_record(req, ApprovalStatus.REJECTED, dec)

    # Query audit records
    records = service.get_audit_records_for_user(user_id=user_id)
    assert len(records) >= 2
    statuses = [r["status"] for r in records]
    assert "pending" in statuses
    assert "rejected" in statuses
