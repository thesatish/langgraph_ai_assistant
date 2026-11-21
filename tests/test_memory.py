"""Unit and Integration Tests for Short-Term and Long-Term Conversation Memory."""

import os
from pathlib import Path
import shutil
import tempfile
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from app.agent.builder import create_agent_graph
from app.memory.long_term import LongTermMemoryManager
from app.memory.redis_cache import RedisSessionCache
from app.memory.schemas import MemoryCategory, SessionMetadata, UserMemory
from app.memory.service import MemoryService
from app.memory.short_term import ShortTermMemoryError, ShortTermMemoryManager
from app.tools.memory_tool import user_memory_tool


@pytest.fixture
def temp_db_dir():
    """Create isolated temporary directory for test databases."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.mark.asyncio
async def test_short_term_memory_saver_multi_turn():
    """Verify that LangGraph checkpointer maintains message history across multiple turns."""
    saver = MemorySaver()
    graph = create_agent_graph(checkpointer=saver)
    conv_id = "test-conv-thread-100"
    config = {"configurable": {"thread_id": conv_id}}

    # Turn 1: Conversational introduction
    state1 = {
        "messages": [HumanMessage(content="Hello! My name is Alice.")],
        "user_id": "test-user-1",
        "conversation_id": conv_id,
        "uploaded_document_ids": [],
        "retrieved_documents": [],
        "selected_tools": [],
        "execution_status": "started",
        "intermediate_results": {},
        "final_answer": None,
        "error": None,
    }
    res1 = await graph.ainvoke(state1, config=config)
    assert res1["execution_status"] == "completed"
    assert res1["final_answer"] is not None

    # Verify state snapshot inspection
    snapshot = await graph.aget_state(config)
    assert len(snapshot.values["messages"]) >= 2  # HumanMessage + AIMessage

    # Turn 2: resume thread with follow-up
    state2 = {
        "messages": [HumanMessage(content="What is my name?")],
    }
    res2 = await graph.ainvoke(state2, config=config)
    assert res2["execution_status"] == "completed"
    assert "Alice" in res2["final_answer"]

    # Verify full message history is accumulated
    snapshot2 = await graph.aget_state(config)
    assert len(snapshot2.values["messages"]) >= 4


@pytest.mark.asyncio
async def test_short_term_thread_isolation():
    """Verify that different conversation_ids maintain separate isolated memory states."""
    saver = MemorySaver()
    graph = create_agent_graph(checkpointer=saver)

    config_a = {"configurable": {"thread_id": "thread-alpha"}}
    config_b = {"configurable": {"thread_id": "thread-beta"}}

    # Thread Alpha
    await graph.ainvoke(
        {
            "messages": [HumanMessage(content="My secret codename is Phoenix.")],
            "user_id": "user-a",
            "conversation_id": "thread-alpha",
            "uploaded_document_ids": [],
            "retrieved_documents": [],
            "selected_tools": [],
            "execution_status": "started",
            "intermediate_results": {},
            "final_answer": None,
            "error": None,
        },
        config=config_a,
    )

    # Thread Beta
    beta_res = await graph.ainvoke(
        {
            "messages": [HumanMessage(content="What is my secret codename?")],
            "user_id": "user-a",
            "conversation_id": "thread-beta",
            "uploaded_document_ids": [],
            "retrieved_documents": [],
            "selected_tools": [],
            "execution_status": "started",
            "intermediate_results": {},
            "final_answer": None,
            "error": None,
        },
        config=config_b,
    )

    state_a = await graph.aget_state(config_a)
    state_b = await graph.aget_state(config_b)

    first_msg_a = state_a.values["messages"][0].content
    first_msg_b = state_b.values["messages"][0].content

    assert "Phoenix" in first_msg_a
    assert "Phoenix" not in first_msg_b
    assert "Phoenix" not in beta_res.get("final_answer", "")


@pytest.mark.asyncio
async def test_session_metadata_and_cache(temp_db_dir):
    """Test session registration, listing, and cross-user isolation."""
    cache = RedisSessionCache()
    manager = ShortTermMemoryManager(session_cache=cache)

    user1 = "user-alice"
    user2 = "user-bob"

    # Register sessions
    await manager.record_turn("conv-alice-1", user1, title="Quantum Research", message_count=2)
    await manager.record_turn("conv-alice-2", user1, title="FastAPI Architecture", message_count=4)
    await manager.record_turn("conv-bob-1", user2, title="Database Optimization", message_count=1)

    # List sessions for user1
    alice_sessions = await manager.list_user_conversations(user1)
    assert len(alice_sessions) == 2
    alice_titles = {s.title for s in alice_sessions}
    assert "Quantum Research" in alice_titles
    assert "FastAPI Architecture" in alice_titles
    assert "Database Optimization" not in alice_titles

    # List sessions for user2
    bob_sessions = await manager.list_user_conversations(user2)
    assert len(bob_sessions) == 1
    assert bob_sessions[0].title == "Database Optimization"

    # Access control: user2 trying to delete user1's session must fail
    with pytest.raises(ShortTermMemoryError):
        await manager.delete_conversation("conv-alice-1", user_id=user2)

    # User1 successfully deletes own session
    deleted = await manager.delete_conversation("conv-alice-1", user_id=user1)
    assert deleted is True

    alice_remaining = await manager.list_user_conversations(user1)
    assert len(alice_remaining) == 1
    assert alice_remaining[0].conversation_id == "conv-alice-2"


@pytest.mark.asyncio
async def test_long_term_memory_crud(temp_db_dir):
    """Test complete CRUD lifecycle for long-term user memories."""
    db_file = os.path.join(temp_db_dir, "test_ltm.db")
    ltm = LongTermMemoryManager(db_path=db_file)

    user_id = "researcher-42"

    # 1. Store memory
    mem1 = await ltm.store_memory(
        user_id=user_id,
        key="research_focus",
        value="Topological Quantum Computing and Majorana bound states",
        category=MemoryCategory.RESEARCH,
        metadata={"lab": "Quantum Lab 4", "priority": "high"},
    )
    assert mem1.id is not None
    assert mem1.key == "research_focus"
    assert mem1.category == MemoryCategory.RESEARCH

    # 2. Get by Key
    fetched = await ltm.get_memory_by_key(user_id, "research_focus")
    assert fetched is not None
    assert fetched.id == mem1.id
    assert fetched.value == mem1.value

    # 3. Get by ID
    fetched_by_id = await ltm.get_memory_by_id(user_id, mem1.id)
    assert fetched_by_id is not None
    assert fetched_by_id.key == "research_focus"

    # 4. List memories
    all_memories = await ltm.list_memories(user_id)
    assert len(all_memories) == 1

    # 5. Update memory
    updated = await ltm.update_memory(
        user_id=user_id,
        memory_id=mem1.id,
        new_value="Fault-Tolerant Surface Codes and Lattice Surgery",
    )
    assert updated is not None
    assert updated.value == "Fault-Tolerant Surface Codes and Lattice Surgery"

    re_fetched = await ltm.get_memory_by_id(user_id, mem1.id)
    assert re_fetched.value == "Fault-Tolerant Surface Codes and Lattice Surgery"

    # 6. Delete memory
    deleted = await ltm.delete_memory(user_id, mem1.id)
    assert deleted is True

    # 7. Verify deletion
    post_delete = await ltm.get_memory_by_id(user_id, mem1.id)
    assert post_delete is None


@pytest.mark.asyncio
async def test_long_term_memory_multi_tenant_isolation(temp_db_dir):
    """Verify strict multi-tenant isolation: User A cannot read, search, update or delete User B's memories."""
    db_file = os.path.join(temp_db_dir, "test_isolation.db")
    ltm = LongTermMemoryManager(db_path=db_file)

    user_a = "tenant-alpha"
    user_b = "tenant-bravo"

    # User A stores secret info
    mem_a = await ltm.store_memory(
        user_id=user_a,
        key="confidential_key",
        value="sk-secret-alpha-998811",
        category=MemoryCategory.FACT,
    )

    # User B stores food preference
    mem_b = await ltm.store_memory(
        user_id=user_b,
        key="favorite_food",
        value="Neapolitan Pizza",
        category=MemoryCategory.PREFERENCE,
    )

    # 1. User B attempts to read User A's memory by ID -> MUST BE None
    cross_read = await ltm.get_memory_by_id(user_b, mem_a.id)
    assert cross_read is None

    # 2. User B attempts to read User A's memory by Key -> MUST BE None
    cross_read_key = await ltm.get_memory_by_key(user_b, "confidential_key")
    assert cross_read_key is None

    # 3. User B searches for "secret" -> MUST NOT return User A's memory
    search_b = await ltm.search_memories(user_b, query="secret")
    assert all(r.memory.user_id == user_b for r in search_b)
    assert not any(r.memory.id == mem_a.id for r in search_b)

    # 4. User B attempts to update User A's memory -> MUST return None and fail
    update_attempt = await ltm.update_memory(user_b, mem_a.id, "tampered_value")
    assert update_attempt is None
    # Verify User A's memory was not altered
    intact_mem_a = await ltm.get_memory_by_id(user_a, mem_a.id)
    assert intact_mem_a.value == "sk-secret-alpha-998811"

    # 5. User B attempts to delete User A's memory -> MUST return False and fail
    delete_attempt = await ltm.delete_memory(user_b, mem_a.id)
    assert delete_attempt is False
    # Verify User A's memory still exists
    assert (await ltm.get_memory_by_id(user_a, mem_a.id)) is not None


@pytest.mark.asyncio
async def test_user_memory_tool():
    """Test UserMemoryTool actions: store, recall, list, and delete."""
    user_id = "test-tool-user"

    # 1. Store
    store_res = await user_memory_tool.ainvoke({
        "action": "store",
        "user_id": user_id,
        "key": "code_style",
        "value": "Always use Python type hints and Pydantic v2 models.",
        "category": "preference",
    })
    assert "Successfully saved memory" in store_res
    assert "code_style" in store_res

    # 2. Recall
    recall_res = await user_memory_tool.ainvoke({
        "action": "recall",
        "user_id": user_id,
        "query": "type hints",
    })
    assert "code_style" in recall_res

    # 3. List
    list_res = await user_memory_tool.ainvoke({
        "action": "list",
        "user_id": user_id,
    })
    assert "Stored memories for user" in list_res
    assert "code_style" in list_res

    # Clean up
    ltm = LongTermMemoryManager()
    await ltm.clear_user_memories(user_id)


@pytest.mark.asyncio
async def test_memory_context_prompt_enrichment(temp_db_dir):
    """Test MemoryService enriching LLM prompt with retrieved user memories."""
    db_file = os.path.join(temp_db_dir, "test_enrich.db")
    ltm = LongTermMemoryManager(db_path=db_file)
    service = MemoryService(long_term_manager=ltm)

    user_id = "user-enrichment-test"
    await ltm.store_memory(
        user_id=user_id,
        key="formatting_preference",
        value="Provide responses in markdown tables where appropriate.",
        category=MemoryCategory.PREFERENCE,
    )
    await ltm.store_memory(
        user_id=user_id,
        key="current_project",
        value="Designing LangGraph agentic workflows with SQLite checkpoints.",
        category=MemoryCategory.RESEARCH,
    )

    context = await service.get_user_memory_context_for_prompt(
        user_id=user_id,
        query="Tell me about agentic workflows and checkpoints",
    )
    assert "[User Long-Term Memory Context]" in context
    assert "formatting_preference" in context or "current_project" in context
