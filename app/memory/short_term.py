"""Short-term conversation memory manager using LangGraph checkpointers, thread-based isolation, and session caching."""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, AsyncIterator, Dict, List, Optional
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph

from app.config.settings import get_settings
from app.core.exceptions import AppException
from app.core.logging import logger
from app.memory.redis_cache import RedisSessionCache, get_redis_cache
from app.memory.schemas import SessionMetadata


class ShortTermMemoryError(AppException):
    """Exception raised by short-term checkpoint memory operations."""
    def __init__(self, message: str, details: Optional[dict] = None) -> None:
        super().__init__(message=message, status_code=500, details=details)


class ShortTermMemoryManager:
    """Manages thread-isolated LangGraph checkpointer states, conversation resumption, and session indexes."""

    def __init__(
        self,
        checkpointer: Optional[BaseCheckpointSaver] = None,
        sqlite_db_path: Optional[str] = "./data/checkpoints.db",
        session_cache: Optional[RedisSessionCache] = None,
    ) -> None:
        self.sqlite_db_path = sqlite_db_path
        if self.sqlite_db_path:
            Path(self.sqlite_db_path).parent.mkdir(parents=True, exist_ok=True)

        self._checkpointer = checkpointer or MemorySaver()
        self.session_cache = session_cache or get_redis_cache()

    @property
    def checkpointer(self) -> BaseCheckpointSaver:
        """Active LangGraph checkpointer saver."""
        return self._checkpointer

    @classmethod
    def create_sqlite_saver(cls, db_path: str = "./data/checkpoints.db") -> SqliteSaver:
        """Create and initialize a persistent synchronous SQLite checkpointer."""
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
        saver = SqliteSaver(conn)
        saver.setup()
        return saver

    @classmethod
    async def create_async_sqlite_saver(cls, db_path: str = "./data/checkpoints.db") -> AsyncSqliteSaver:
        """Create and initialize a persistent asynchronous SQLite checkpointer."""
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        saver = AsyncSqliteSaver.from_conn_string(db_path)
        await saver.setup()
        return saver

    def get_thread_config(self, conversation_id: str) -> Dict[str, Any]:
        """Construct LangGraph runtime configuration bound to thread_id."""
        return {
            "configurable": {
                "thread_id": str(conversation_id).strip(),
            }
        }

    async def record_turn(
        self,
        conversation_id: str,
        user_id: str,
        title: Optional[str] = None,
        last_message: Optional[str] = None,
        message_count: Optional[int] = None,
    ) -> SessionMetadata:
        """Update or register thread session metadata in session index."""
        existing = self.session_cache.get_session_metadata(conversation_id)
        now_iso = datetime.now(timezone.utc).isoformat()

        if existing:
            # Enforce cross-user tenant isolation
            if existing.user_id != user_id:
                raise ShortTermMemoryError(
                    f"Access denied: Thread '{conversation_id}' belongs to another user."
                )
            count = message_count if message_count is not None else existing.message_count + 1
            meta = SessionMetadata(
                conversation_id=conversation_id,
                user_id=user_id,
                title=title or existing.title,
                created_at=existing.created_at,
                updated_at=now_iso,
                message_count=count,
                last_message=last_message or existing.last_message,
            )
        else:
            meta = SessionMetadata(
                conversation_id=conversation_id,
                user_id=user_id,
                title=title or f"Chat {conversation_id[:8]}",
                created_at=now_iso,
                updated_at=now_iso,
                message_count=message_count or 1,
                last_message=last_message,
            )

        self.session_cache.set_session_metadata(meta)
        return meta

    async def get_state(
        self,
        graph: CompiledStateGraph,
        conversation_id: str,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Fetch current thread state snapshot with tenant verification."""
        if user_id:
            meta = self.session_cache.get_session_metadata(conversation_id)
            if meta and meta.user_id != user_id:
                raise ShortTermMemoryError(
                    f"Access denied: Thread '{conversation_id}' belongs to another user."
                )

        config = self.get_thread_config(conversation_id)
        state_snapshot = await graph.aget_state(config)
        return state_snapshot.values if state_snapshot else {}

    async def get_state_history(
        self,
        graph: CompiledStateGraph,
        conversation_id: str,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve full checkpoint state history for thread inspection."""
        if user_id:
            meta = self.session_cache.get_session_metadata(conversation_id)
            if meta and meta.user_id != user_id:
                raise ShortTermMemoryError(
                    f"Access denied: Thread '{conversation_id}' belongs to another user."
                )

        config = self.get_thread_config(conversation_id)
        history = []
        async for state in graph.aget_state_history(config):
            history.append({
                "config": state.config,
                "values": state.values,
                "next": state.next,
                "created_at": getattr(state, "created_at", None),
            })
        return history

    async def list_user_conversations(self, user_id: str) -> List[SessionMetadata]:
        """List all active conversation sessions for a user."""
        return self.session_cache.list_user_sessions(user_id)

    async def delete_conversation(self, conversation_id: str, user_id: str) -> bool:
        """Delete thread session metadata and invalidate caches."""
        meta = self.session_cache.get_session_metadata(conversation_id)
        if meta and meta.user_id != user_id:
            raise ShortTermMemoryError(
                f"Access denied: Thread '{conversation_id}' belongs to another user."
            )
        self.session_cache.invalidate_state(conversation_id)
        return self.session_cache.delete_session(user_id, conversation_id)


_default_short_term_manager: Optional[ShortTermMemoryManager] = None


def get_short_term_memory_manager() -> ShortTermMemoryManager:
    """Retrieve singleton ShortTermMemoryManager."""
    global _default_short_term_manager
    if _default_short_term_manager is None:
        _default_short_term_manager = ShortTermMemoryManager()
    return _default_short_term_manager

