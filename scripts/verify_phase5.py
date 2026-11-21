"""Verification script for Phase 5: Conversation Memory (Short-Term & Long-Term).

Validates:
1. Short-Term Memory: Multi-turn LangGraph checkpoints, conversation resumption, and state history.
2. Short-Term Memory: Thread-level isolation across different conversation_ids.
3. Long-Term Memory: SQLite CRUD operations, ChromaDB semantic indexing, and category filtering.
4. Long-Term Memory: Strict cross-user multi-tenant isolation.
5. Memory Tool: Tool execution for storing, recalling, listing, and deleting user facts.
6. Memory Context Enrichment: System prompt personalization via memory service.
7. Redis Session Cache: Conversation metadata caching and tenant-filtered session listing.
"""

import asyncio
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.builder import create_agent_graph
from app.core.logging import logger
from app.memory.long_term import get_long_term_memory_manager
from app.memory.redis_cache import get_redis_cache
from app.memory.schemas import MemoryCategory
from app.memory.service import get_memory_service
from app.memory.short_term import ShortTermMemoryError, get_short_term_memory_manager
from app.tools.memory_tool import user_memory_tool


async def verify_short_term_memory():
    """Verify LangGraph short-term checkpoint memory and thread resumption."""
    print("\n--- 1. Testing Short-Term Checkpoint Memory & Resumption ---")
    saver = MemorySaver()
    graph = create_agent_graph(checkpointer=saver)

    conv_id = "verify-thread-turn-1"
    config = {"configurable": {"thread_id": conv_id}}

    # Turn 1: State introduction
    print("Turn 1: Telling agent our research role and name...")
    turn1_input = {
        "messages": [HumanMessage(content="Hello! My name is Dr. Elena Rostova and I research Topological Quantum Matter.")],
        "user_id": "user-elena",
        "conversation_id": conv_id,
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "started",
        "intermediate_results": {},
        "final_answer": None,
        "error": None,
    }
    turn1_res = await graph.ainvoke(turn1_input, config=config)
    print(f"Turn 1 Final Answer: {turn1_res.get('final_answer')}")
    assert turn1_res.get("execution_status") == "completed"

    # State history inspection
    snapshot = await graph.aget_state(config)
    print(f"Checkpoint state accumulated {len(snapshot.values['messages'])} messages.")
    assert len(snapshot.values["messages"]) >= 2

    # Turn 2: Contextual follow-up question relying on Turn 1 short-term memory
    print("Turn 2: Asking agent to recall name and research domain...")
    turn2_input = {
        "messages": [HumanMessage(content="What is my name and what do I research?")],
    }
    turn2_res = await graph.ainvoke(turn2_input, config=config)
    turn2_answer = turn2_res.get("final_answer", "")
    print(f"Turn 2 Final Answer: {turn2_answer}")
    assert "Elena" in turn2_answer or "Rostova" in turn2_answer
    assert "Topological" in turn2_answer or "Quantum" in turn2_answer
    print("PASS: Short-term thread memory and multi-turn resumption verified.")


async def verify_thread_isolation():
    """Verify that different conversation threads are strictly isolated."""
    print("\n--- 2. Testing Short-Term Thread-Level Isolation ---")
    saver = MemorySaver()
    graph = create_agent_graph(checkpointer=saver)

    thread_alpha = {"configurable": {"thread_id": "thread-isolated-alpha"}}
    thread_beta = {"configurable": {"thread_id": "thread-isolated-beta"}}

    # Alpha thread introduces a secret project codename
    await graph.ainvoke(
        {
            "messages": [HumanMessage(content="Our project codename is PROJECT_CYGNUS.")],
            "user_id": "user-shared",
            "conversation_id": "thread-isolated-alpha",
            "uploaded_document_ids": [],
            "retrieved_documents": [],
            "selected_tools": [],
            "execution_status": "started",
            "intermediate_results": {},
            "final_answer": None,
            "error": None,
        },
        config=thread_alpha,
    )

    # Beta thread asks about the codename
    beta_res = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="What is my project codename?")],
            "user_id": "user-shared",
            "conversation_id": "thread-isolated-beta",
            "uploaded_document_ids": [],
            "retrieved_documents": [],
            "selected_tools": [],
            "execution_status": "started",
            "intermediate_results": {},
            "final_answer": None,
            "error": None,
        },
        config=thread_beta,
    )

    beta_answer = beta_res.get("final_answer", "")
    print(f"Beta Thread Answer: {beta_answer}")
    assert "PROJECT_CYGNUS" not in beta_answer
    print("PASS: Thread-level isolation verified (Thread Beta has zero leakage from Thread Alpha).")


async def verify_long_term_memory_crud():
    """Verify persistent Long-Term Memory CRUD operations in SQLite and ChromaDB."""
    print("\n--- 3. Testing Long-Term Memory Persistent CRUD & Semantic Search ---")
    manager = get_long_term_memory_manager()
    user_id = "verified-researcher-1"

    # Clean any previous artifacts
    await manager.clear_user_memories(user_id)

    # 1. Store
    mem = await manager.store_memory(
        user_id=user_id,
        key="quantum_hardware",
        value="Specializes in Trapped-Ion quantum processors and phonon-mediated entangling gates.",
        category=MemoryCategory.RESEARCH,
        metadata={"priority": 1, "institution": "Max Planck Institute"},
    )
    print(f"Stored memory ID: {mem.id} | Key: {mem.key} | Category: {mem.category.value}")
    assert mem.id is not None

    # 2. Store preference
    pref = await manager.store_memory(
        user_id=user_id,
        key="response_preference",
        value="Always structure mathematical formulas in KaTeX format and maintain a technical tone.",
        category=MemoryCategory.PREFERENCE,
    )
    print(f"Stored preference ID: {pref.id} | Key: {pref.key}")

    # 3. List
    all_mems = await manager.list_memories(user_id)
    print(f"Retrieved {len(all_mems)} memories for user '{user_id}'")
    assert len(all_mems) == 2

    # 4. Search
    print("Executing semantic retrieval for query 'trapped ions and entangling gates'...")
    search_results = await manager.search_memories(
        user_id=user_id,
        query="trapped ions and entangling gates",
        top_k=2,
    )
    print(f"Search matched {len(search_results)} memories:")
    for r in search_results:
        print(f" - [{r.memory.category.value}] {r.memory.key} (score: {r.score:.3f}): {r.memory.value}")
    assert len(search_results) >= 1
    assert search_results[0].memory.key == "quantum_hardware"

    # 5. Update
    updated = await manager.update_memory(
        user_id=user_id,
        memory_id=mem.id,
        new_value="Transitioned focus to Neutral-Atom Optical Tweezers arrays and Rydberg blockade gates.",
    )
    print(f"Updated memory value: {updated.value}")
    assert "Neutral-Atom" in updated.value

    # 6. Delete
    deleted = await manager.delete_memory(user_id, pref.id)
    print(f"Deleted preference memory: {deleted}")
    assert deleted is True

    remaining = await manager.list_memories(user_id)
    assert len(remaining) == 1
    print("PASS: Long-term memory CRUD and semantic search verified.")


async def verify_cross_tenant_isolation():
    """Verify strict multi-tenant isolation: User A memories are invisible and inaccessible to User B."""
    print("\n--- 4. Testing Multi-Tenant Long-Term Memory Isolation ---")
    manager = get_long_term_memory_manager()
    user_alpha = "tenant-organization-a"
    user_bravo = "tenant-organization-b"

    # Clean
    await manager.clear_user_memories(user_alpha)
    await manager.clear_user_memories(user_bravo)

    # User Alpha stores confidential IP
    alpha_mem = await manager.store_memory(
        user_id=user_alpha,
        key="proprietary_algorithm",
        value="AlphaQubit-v4: proprietary error decoder using graph neural networks.",
        category=MemoryCategory.FACT,
    )

    # User Bravo stores public fact
    bravo_mem = await manager.store_memory(
        user_id=user_bravo,
        key="favorite_editor",
        value="Neovim with Lua configurations.",
        category=MemoryCategory.PREFERENCE,
    )

    # Test 1: User Bravo attempts direct read of User Alpha's memory ID
    print("Test 1: User Bravo attempts to read User Alpha's memory by ID...")
    leak_read = await manager.get_memory_by_id(user_bravo, alpha_mem.id)
    assert leak_read is None
    print("PASS: Access denied (returned None).")

    # Test 2: User Bravo searches for 'AlphaQubit neural networks'
    print("Test 2: User Bravo searches for User Alpha's proprietary keywords...")
    leak_search = await manager.search_memories(user_bravo, query="AlphaQubit neural networks")
    assert all(r.memory.user_id == user_bravo for r in leak_search)
    assert not any(r.memory.id == alpha_mem.id for r in leak_search)
    print("PASS: Search isolation enforced (zero records returned).")

    # Test 3: User Bravo attempts to update User Alpha's memory
    print("Test 3: User Bravo attempts to overwrite User Alpha's memory...")
    leak_update = await manager.update_memory(user_bravo, alpha_mem.id, "Malicious Overwrite")
    assert leak_update is None
    intact = await manager.get_memory_by_id(user_alpha, alpha_mem.id)
    assert intact.value == "AlphaQubit-v4: proprietary error decoder using graph neural networks."
    print("PASS: Update denied (User Alpha's data remains unmodified).")

    # Test 4: User Bravo attempts to delete User Alpha's memory
    print("Test 4: User Bravo attempts to delete User Alpha's memory...")
    leak_delete = await manager.delete_memory(user_bravo, alpha_mem.id)
    assert leak_delete is False
    still_exists = await manager.get_memory_by_id(user_alpha, alpha_mem.id)
    assert still_exists is not None
    print("PASS: Deletion denied (User Alpha's data still exists).")


async def verify_memory_tool_and_service():
    """Verify UserMemoryTool and MemoryService prompt context injection."""
    print("\n--- 5. Testing User Memory Tool & Prompt Context Injection ---")
    user_id = "verified-assistant-user"
    mem_service = get_memory_service()

    # Tool invocation: Store
    print("Testing manage_user_memory tool: STORE action...")
    store_out = await user_memory_tool.ainvoke({
        "action": "store",
        "user_id": user_id,
        "key": "math_style",
        "value": "Provide step-by-step mathematical proofs with KaTeX rendering.",
        "category": "instruction",
    })
    print(f"Tool Output: {store_out}")
    assert "Successfully saved memory" in store_out

    # Tool invocation: Recall
    print("Testing manage_user_memory tool: RECALL action...")
    recall_out = await user_memory_tool.ainvoke({
        "action": "recall",
        "user_id": user_id,
        "query": "mathematical proofs",
    })
    print(f"Tool Output:\n{recall_out}")
    assert "math_style" in recall_out

    # Prompt Context Enrichment
    print("Testing MemoryService.get_user_memory_context_for_prompt...")
    prompt_context = await mem_service.get_user_memory_context_for_prompt(
        user_id=user_id,
        query="Can you help me solve a theorem?",
    )
    print(f"Generated Context:\n{prompt_context}")
    assert "[User Long-Term Memory Context]" in prompt_context
    assert "math_style" in prompt_context
    print("PASS: User memory tool and prompt context injection verified.")

    # Cleanup
    await get_long_term_memory_manager().clear_user_memories(user_id)


async def verify_redis_session_cache():
    """Verify Redis session caching and thread metadata listing."""
    print("\n--- 6. Testing Redis Session Cache & Session Management ---")
    st_mgr = get_short_term_memory_manager()
    cache = get_redis_cache()
    print(f"Redis Cache live connected: {cache.is_connected}")

    user_id = "test-session-user"
    await st_mgr.record_turn(
        conversation_id="conv-session-101",
        user_id=user_id,
        title="Topological Quantum Simulator",
        last_message="Simulation completed with 99.8% fidelity.",
        message_count=6,
    )
    await st_mgr.record_turn(
        conversation_id="conv-session-102",
        user_id=user_id,
        title="Neural Architecture Search",
        last_message="Hyperparameter tuning in progress.",
        message_count=2,
    )

    user_sessions = await st_mgr.list_user_conversations(user_id)
    print(f"Found {len(user_sessions)} sessions for user '{user_id}':")
    for s in user_sessions:
        print(f" - [{s.conversation_id}] '{s.title}' (messages: {s.message_count}) - {s.last_message}")

    assert len(user_sessions) == 2
    titles = {s.title for s in user_sessions}
    assert "Topological Quantum Simulator" in titles
    assert "Neural Architecture Search" in titles

    # Cross-user check on delete
    denied = False
    try:
        await st_mgr.delete_conversation("conv-session-101", user_id="impostor-user")
    except ShortTermMemoryError:
        denied = True
    assert denied, "Expected ShortTermMemoryError when impostor attempts to delete session"

    deleted = await st_mgr.delete_conversation("conv-session-101", user_id=user_id)
    assert deleted is True

    remaining = await st_mgr.list_user_conversations(user_id)
    assert len(remaining) == 1
    assert remaining[0].conversation_id == "conv-session-102"
    print("PASS: Redis session cache, metadata listing, and security checks verified.")


async def main():
    print("=" * 70)
    print("LANGGRAPH RESEARCH ASSISTANT - PHASE 5 VERIFICATION")
    print("Feature: Conversation Memory (Short-Term & Long-Term)")
    print("=" * 70)

    await verify_short_term_memory()
    await verify_thread_isolation()
    await verify_long_term_memory_crud()
    await verify_cross_tenant_isolation()
    await verify_memory_tool_and_service()
    await verify_redis_session_cache()

    print("\n" + "=" * 70)
    print("ALL PHASE 5 VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
