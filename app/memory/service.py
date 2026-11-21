"""Unified Memory Service orchestrating Short-Term conversation state, Long-Term user facts, and prompt context enrichment."""

from typing import Any, Dict, List, Optional
from langchain_core.messages import BaseMessage

from app.core.logging import logger
from app.memory.long_term import LongTermMemoryManager, get_long_term_memory_manager
from app.memory.schemas import MemoryCategory, MemorySearchResult, SessionMetadata, UserMemory
from app.memory.short_term import ShortTermMemoryManager, get_short_term_memory_manager


class MemoryService:
    """Orchestrates short-term thread checkpoints and long-term user memories."""

    def __init__(
        self,
        short_term_manager: Optional[ShortTermMemoryManager] = None,
        long_term_manager: Optional[LongTermMemoryManager] = None,
    ) -> None:
        self.short_term = short_term_manager or get_short_term_memory_manager()
        self.long_term = long_term_manager or get_long_term_memory_manager()

    async def get_user_memory_context_for_prompt(
        self,
        user_id: str,
        query: str,
        top_k: int = 4,
    ) -> str:
        """Retrieve relevant user preferences and facts, formatted for system prompt injection."""
        clean_user_id = str(user_id).strip()
        if not clean_user_id:
            return ""

        try:
            results = await self.long_term.search_memories(
                user_id=clean_user_id,
                query=query,
                top_k=top_k,
            )

            if not results:
                # Fallback: check if user has general preferences or instructions
                prefs = await self.long_term.list_memories(clean_user_id, category=MemoryCategory.PREFERENCE)
                insts = await self.long_term.list_memories(clean_user_id, category=MemoryCategory.INSTRUCTION)
                combined = prefs[:2] + insts[:2]
                if not combined:
                    return ""
                results = [MemorySearchResult(memory=m, score=1.0) for m in combined]

            lines = ["\n[User Long-Term Memory Context]"]
            for r in results:
                mem = r.memory
                lines.append(f"- [{mem.category.value}] {mem.key}: {mem.value}")
            lines.append("Use these preferences/facts naturally when responding to the user.\n")
            return "\n".join(lines)

        except Exception as e:
            logger.warning(f"Error enriching prompt with long-term memory: {e}")
            return ""

    async def remember(
        self,
        user_id: str,
        key: str,
        value: str,
        category: MemoryCategory = MemoryCategory.FACT,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> UserMemory:
        """Store or update a user fact or preference in long-term memory."""
        return await self.long_term.store_memory(
            user_id=user_id,
            key=key,
            value=value,
            category=category,
            metadata=metadata,
        )

    async def recall(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        category: Optional[MemoryCategory] = None,
    ) -> List[MemorySearchResult]:
        """Search user memories semantically."""
        return await self.long_term.search_memories(
            user_id=user_id,
            query=query,
            top_k=top_k,
            category=category,
        )

    async def forget(self, user_id: str, memory_id: str) -> bool:
        """Delete specific memory entry."""
        return await self.long_term.delete_memory(user_id, memory_id)

    async def get_user_profile(self, user_id: str) -> List[UserMemory]:
        """Fetch all long-term memories for a user."""
        return await self.long_term.list_memories(user_id)


_default_memory_service: Optional[MemoryService] = None


def get_memory_service() -> MemoryService:
    """Retrieve singleton MemoryService."""
    global _default_memory_service
    if _default_memory_service is None:
        _default_memory_service = MemoryService()
    return _default_memory_service

