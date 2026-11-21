"""End-to-End Verification Script for Phase 6: Human-in-the-Loop Approval Workflows.

Demonstrates:
1. Policy-driven sensitive action detection via HITLGatekeeper.
2. LangGraph native execution pause using interrupt().
3. Checkpoint state persistence and pending interrupt inspection.
4. Resumption via Command(resume=ApprovalDecision) for approval and rejection paths.
5. In-flight argument modification by human reviewers.
6. Database mutation safety and authorization.
7. Audit trail logging and compliance tracking in SQLite.
"""

import asyncio
import os
import sqlite3
import sys
from unittest.mock import AsyncMock, MagicMock, patch

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.builder import create_agent_graph
from app.agent.state import AgentState
from app.core.logging import logger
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


def print_banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def print_section(text: str) -> None:
    print(f"\n--- {text} ---")


async def main() -> None:
    print_banner("LANGGRAPH RESEARCH ASSISTANT - PHASE 6 VERIFICATION\nFeature: Human-in-the-Loop (HITL) Workflows")

    gatekeeper = get_hitl_gatekeeper()
    hitl_service = get_hitl_service()
    email_dispatcher.clear()
    external_action_registry.clear()

    # -------------------------------------------------------------
    # 1. Verify Gatekeeper Security Policies
    # -------------------------------------------------------------
    print_section("1. Gatekeeper Sensitive Action Policy Classification")
    test_cases = [
        ("send_email", {"recipient": "advisor@mit.edu", "subject": "Paper", "body": "Body"}, True, SensitiveActionType.SEND_EMAIL),
        ("database_mutation", {"operation": "update", "record_id": "rec-101", "status": "Archived"}, True, SensitiveActionType.DATABASE_MUTATION),
        ("external_action", {"service_name": "cloud_deploy", "action_type": "deploy"}, True, SensitiveActionType.EXTERNAL_ACTION),
        ("manage_user_memory", {"action": "delete", "key": "secret_key"}, True, SensitiveActionType.MEMORY_DELETION),
        ("manage_user_memory", {"action": "store", "key": "fav_color", "value": "blue"}, False, None),
        ("manage_user_memory", {"action": "recall", "query": "quantum"}, False, None),
        ("calculator", {"expression": "25 * 4"}, False, None),
        ("datetime_tool", {"action": "current_time"}, False, None),
        ("database_search", {"query": "Topological quantum"}, False, None),
        ("web_search", {"query": "latest python release"}, False, None),
    ]

    for tool_name, args, should_require, expected_type in test_cases:
        req = gatekeeper.check_requires_approval(tool_name, args)
        if should_require:
            assert req is not None, f"Tool '{tool_name}' should require approval but did not!"
            assert req.action_type == expected_type, f"Expected {expected_type}, got {req.action_type}"
            print(f" [✓] SENSITIVE: '{tool_name}' intercepted -> {req.action_type.value} | {req.description[:60]}...")
        else:
            assert req is None, f"Tool '{tool_name}' should NOT require approval but did!"
            print(f" [✓] SAFE     : '{tool_name}' allowed without human interrupt")

    print("PASS: Policy engine accurately discriminates sensitive vs safe operations.")

    # -------------------------------------------------------------
    # 2. Email Transmission Workflow: Interruption & Approval
    # -------------------------------------------------------------
    print_section("2. Email Transmission Workflow (Approval Path)")
    thread_email_app = "verify-thread-email-app-101"
    checkpointer1 = MemorySaver()
    graph1 = create_agent_graph(checkpointer=checkpointer1)

    mock_llm1 = MagicMock()
    mock_llm1.bind_tools.return_value = mock_llm1
    mock_llm1.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {
                            "recipient": "dean@harvard.edu",
                            "subject": "Research Grant Proposal v3",
                            "body": "Attached is the revised Topological Quantum Matter grant proposal.",
                        },
                        "id": "call_email_001",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="The research proposal was successfully delivered via email."),
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm1):
        config1 = {"configurable": {"thread_id": thread_email_app}}
        print("Invoking graph: User requests sending proposal to dean@harvard.edu...")
        halt_res = await graph1.ainvoke(
            {
                "messages": [HumanMessage(content="Send email with proposal to dean@harvard.edu")],
                "user_id": "prof-rostova",
                "conversation_id": thread_email_app,
                "uploaded_document_ids": [],
                "retrieved_documents": [],
                "selected_tools": [],
                "execution_status": "init",
                "intermediate_results": {},
                "pending_approval": None,
                "final_answer": None,
                "error": None,
            },
            config=config1,
        )

        assert "__interrupt__" in halt_res, "Execution should have paused via interrupt()!"
        intr_val = halt_res["__interrupt__"][0].value
        print(f"Workflow paused via interrupt(). Pending action: {intr_val['description']}")

        # State inspection via HITLService
        pending_req = hitl_service.inspect_pending_interrupt(graph1, thread_email_app)
        assert pending_req is not None
        assert pending_req.tool_name == "send_email"
        print(f"Inspected pending state from checkpointer: Request ID {pending_req.request_id}")
        assert len(email_dispatcher.sent_emails) == 0, "No email should be sent prior to approval!"

        # Reviewer approves
        print("Human Reviewer [Prof. Elena Rostova] approves execution...")
        decision_app = ApprovalDecision(
            approved=True,
            reason="Grant proposal approved for external transmission.",
            reviewer="Prof. Elena Rostova",
        )
        final_res1 = await hitl_service.resume_workflow(graph1, thread_email_app, decision_app)

        assert len(email_dispatcher.sent_emails) == 1
        sent_item = email_dispatcher.sent_emails[0]
        print(f"Email dispatched: To='{sent_item['recipient']}' | Subject='{sent_item['subject']}' | ID='{sent_item['id']}'")
        print("PASS: Email approval path executed and verified.")

    # -------------------------------------------------------------
    # 3. Email Transmission Workflow: Interruption & Rejection
    # -------------------------------------------------------------
    print_section("3. Email Transmission Workflow (Rejection Path)")
    thread_email_rej = "verify-thread-email-rej-102"
    checkpointer2 = MemorySaver()
    graph2 = create_agent_graph(checkpointer=checkpointer2)
    email_dispatcher.clear()

    mock_llm2 = MagicMock()
    mock_llm2.bind_tools.return_value = mock_llm2
    mock_llm2.ainvoke = AsyncMock(
        return_value=AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "send_email",
                    "args": {
                        "recipient": "unauthorized-external@shadow-leak.org",
                        "subject": "CONFIDENTIAL Quantum Key Schedule",
                        "body": "Raw encryption keys attached.",
                    },
                    "id": "call_email_002",
                    "type": "tool_call",
                }
            ],
        )
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm2):
        config2 = {"configurable": {"thread_id": thread_email_rej}}
        print("Invoking graph: Proposed sensitive email to external untrusted address...")
        halt_res2 = await graph2.ainvoke(
            {
                "messages": [HumanMessage(content="Email keys to unauthorized-external@shadow-leak.org")],
                "user_id": "analyst-2",
                "conversation_id": thread_email_rej,
                "uploaded_document_ids": [],
                "retrieved_documents": [],
                "selected_tools": [],
                "execution_status": "init",
                "intermediate_results": {},
                "pending_approval": None,
                "final_answer": None,
                "error": None,
            },
            config=config2,
        )

        assert "__interrupt__" in halt_res2
        print("Execution paused at approval gate.")

        # Security Auditor REJECTS
        print("Human Reviewer [Security Auditor] REJECTS execution...")
        decision_rej = ApprovalDecision(
            approved=False,
            reason="Exfiltration violation: External recipient is untrusted.",
            reviewer="SecOps-Officer-44",
        )
        final_res2 = await hitl_service.resume_workflow(graph2, thread_email_rej, decision_rej)

        assert len(email_dispatcher.sent_emails) == 0, "Email MUST NOT be sent when rejected!"
        print(f"Final Answer: {final_res2.get('final_answer')}")
        assert "rejected" in final_res2.get("final_answer", "").lower()
        print("PASS: Rejection cleanly intercepted and prevented unauthorized communication.")

    # -------------------------------------------------------------
    # 4. Database Mutation Safety (Update & Delete with Auth)
    # -------------------------------------------------------------
    print_section("4. Database Mutation Approval & Multi-Tenant Safety")
    conn = sqlite3.connect("./data/app.db")
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT OR REPLACE INTO research_records (id, user_id, title, category, status, summary)
        VALUES ('rec-verify-phase6', 'verified-researcher-1', 'Majorana Zero Mode Lattice', 'Quantum', 'Draft', 'Simulation model')
        """
    )
    conn.commit()
    conn.close()

    thread_db = "verify-thread-db-301"
    checkpointer3 = MemorySaver()
    graph3 = create_agent_graph(checkpointer=checkpointer3)

    mock_llm3 = MagicMock()
    mock_llm3.bind_tools.return_value = mock_llm3
    mock_llm3.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "database_mutation",
                        "args": {
                            "operation": "update",
                            "record_id": "rec-verify-phase6",
                            "status": "Production_Published",
                            "user_id": "verified-researcher-1",
                        },
                        "id": "call_db_verify",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Record rec-verify-phase6 has been updated to Production_Published."),
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm3):
        config3 = {"configurable": {"thread_id": thread_db}}
        print("Invoking graph: User requests promoting research record to Production_Published...")
        halt_db = await graph3.ainvoke(
            {
                "messages": [HumanMessage(content="Promote record rec-verify-phase6 to Production_Published")],
                "user_id": "verified-researcher-1",
                "conversation_id": thread_db,
                "uploaded_document_ids": [],
                "retrieved_documents": [],
                "selected_tools": [],
                "execution_status": "init",
                "intermediate_results": {},
                "pending_approval": None,
                "final_answer": None,
                "error": None,
            },
            config=config3,
        )

        assert "__interrupt__" in halt_db
        print("Paused for database modification confirmation.")

        # Approve database promotion
        decision_db = ApprovalDecision(
            approved=True,
            reason="Peer review completed and verified.",
            reviewer="Principal-Investigator",
        )
        await hitl_service.resume_workflow(graph3, thread_db, decision_db)

        # Verify record in SQLite was actually mutated
        conn = sqlite3.connect("./data/app.db")
        cursor = conn.cursor()
        cursor.execute("SELECT status FROM research_records WHERE id = 'rec-verify-phase6'")
        updated_status = cursor.fetchone()[0]
        conn.close()

        assert updated_status == "Production_Published"
        print(f"Database record 'rec-verify-phase6' status in SQLite: '{updated_status}'")
        print("PASS: Database mutation executed safely upon verified approval.")

    # -------------------------------------------------------------
    # 5. In-Flight Parameter Modification by Human Operator
    # -------------------------------------------------------------
    print_section("5. In-Flight Tool Argument Modification by Operator")
    thread_mod = "verify-thread-mod-401"
    checkpointer4 = MemorySaver()
    graph4 = create_agent_graph(checkpointer=checkpointer4)
    email_dispatcher.clear()

    mock_llm4 = MagicMock()
    mock_llm4.bind_tools.return_value = mock_llm4
    mock_llm4.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "send_email",
                        "args": {
                            "recipient": "draft-inbox@placeholder.com",
                            "subject": "Initial Draft",
                            "body": "Please review preliminary calculations.",
                        },
                        "id": "call_mod_001",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Sent to modified recipient."),
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm4):
        config4 = {"configurable": {"thread_id": thread_mod}}
        await graph4.ainvoke(
            {
                "messages": [HumanMessage(content="Email results to draft-inbox@placeholder.com")],
                "user_id": "analyst-1",
                "conversation_id": thread_mod,
                "uploaded_document_ids": [],
                "retrieved_documents": [],
                "selected_tools": [],
                "execution_status": "init",
                "intermediate_results": {},
                "pending_approval": None,
                "final_answer": None,
                "error": None,
            },
            config=config4,
        )

        print("Original proposed recipient: 'draft-inbox@placeholder.com'")
        print("Reviewer approves WITH parameter modification: 'lead-editor@oxford.ac.uk'")

        decision_mod = ApprovalDecision(
            approved=True,
            modified_args={
                "recipient": "lead-editor@oxford.ac.uk",
                "subject": "Final Authorized Calculations [Reviewed]",
            },
            reviewer="Senior-Editor-99",
        )
        await hitl_service.resume_workflow(graph4, thread_mod, decision_mod)

        assert len(email_dispatcher.sent_emails) == 1
        dispatched_mail = email_dispatcher.sent_emails[0]
        assert dispatched_mail["recipient"] == "lead-editor@oxford.ac.uk"
        assert dispatched_mail["subject"] == "Final Authorized Calculations [Reviewed]"
        print(f"Verified dispatched email recipient: '{dispatched_mail['recipient']}'")
        print(f"Verified dispatched email subject  : '{dispatched_mail['subject']}'")
        print("PASS: Reviewer in-flight argument modification applied successfully.")

    # -------------------------------------------------------------
    # 6. External Action (Cloud Deployment / Webhook)
    # -------------------------------------------------------------
    print_section("6. External Action (Cloud Deployment / Webhook)")
    thread_ext = "verify-thread-ext-501"
    checkpointer5 = MemorySaver()
    graph5 = create_agent_graph(checkpointer=checkpointer5)
    external_action_registry.clear()

    mock_llm5 = MagicMock()
    mock_llm5.bind_tools.return_value = mock_llm5
    mock_llm5.ainvoke = AsyncMock(
        side_effect=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "external_action",
                        "args": {
                            "service_name": "cloud_deploy",
                            "action_type": "deploy_quantum_simulator",
                            "parameters": {"cluster": "us-east-cluster-01", "gpu_nodes": 8},
                        },
                        "id": "call_ext_verify",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Cluster deployment dispatched."),
        ]
    )

    with patch("app.llm.factory.LLMFactory.create_resilient_llm", return_value=mock_llm5):
        config5 = {"configurable": {"thread_id": thread_ext}}
        await graph5.ainvoke(
            {
                "messages": [HumanMessage(content="Deploy quantum simulator to cloud cluster")],
                "user_id": "cloud-admin",
                "conversation_id": thread_ext,
                "uploaded_document_ids": [],
                "retrieved_documents": [],
                "selected_tools": [],
                "execution_status": "init",
                "intermediate_results": {},
                "pending_approval": None,
                "final_answer": None,
                "error": None,
            },
            config=config5,
        )

        assert len(external_action_registry.dispatched_actions) == 0
        print("External cloud deployment safely paused at approval gate.")

        # Approve deployment
        await hitl_service.resume_workflow(
            graph5,
            thread_ext,
            ApprovalDecision(approved=True, reviewer="Infrastructure-Lead"),
        )

        assert len(external_action_registry.dispatched_actions) == 1
        deployed = external_action_registry.dispatched_actions[0]
        print(f"Dispatched external action: Service='{deployed['service']}' | Action='{deployed['action']}' | Nodes={deployed['parameters'].get('gpu_nodes')}")
        print("PASS: External cloud action approved and dispatched.")

    # -------------------------------------------------------------
    # 7. Audit Trail Persistence & Compliance Retrieval
    # -------------------------------------------------------------
    print_section("7. Compliance Audit Trail Verification")
    audit_records = hitl_service.get_audit_records_for_user(user_id="prof-rostova", limit=10)
    print(f"Retrieved {len(audit_records)} audit event(s) for user 'prof-rostova':")
    for r in audit_records:
        print(f" - [{r['status'].upper()}] Req={r['request_id']} | Tool={r['tool_name']} | Action={r['action_type']} | Reviewer={r['reviewer']}")

    assert len(audit_records) >= 2, "Expected at least 2 audit events (pending and approved)!"
    print("PASS: SQLite compliance audit trail verified.")

    print_banner("ALL PHASE 6 VERIFICATION CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(main())

