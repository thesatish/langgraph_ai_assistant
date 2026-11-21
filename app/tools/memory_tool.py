"""Tool for managing long-term user memories, preferences, and facts."""

from enum import Enum
from typing import Any, Dict, List, Optional, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.core.logging import logger
from app.memory.long_term import get_long_term_memory_manager
from app.memory.schemas import MemoryCategory


class MemoryAction(str, Enum):
    """Allowed actions on user long-term memory."""
    STORE = "store"
    RECALL = "recall"
    LIST = "list"
    DELETE = "delete"


class MemoryInput(BaseModel):
    """Schema for memory tool invocation."""
    action: MemoryAction = Field(
        ...,
        description="Operation to perform: 'store' to record a fact/preference, 'recall' to search memories, 'list' to list all memories, or 'delete' to remove a memory.",
    )
    user_id: str = Field(
        ...,
        description="Unique user identifier enforcing strict tenant isolation.",
    )
    key: Optional[str] = Field(
        default=None,
        description="Concise topic or descriptor (e.g. 'coding_style', 'research_topic', 'favorite_framework'). Required for 'store'.",
    )
    value: Optional[str] = Field(
        default=None,
        description="Detailed memory text to store. Required for 'store'.",
    )
    query: Optional[str] = Field(
        default=None,
        description="Search query to locate relevant memories. Required for 'recall'.",
    )
    category: Optional[str] = Field(
        default=None,
        description="Category classification: 'preference', 'fact', 'research', or 'instruction'. Leave blank to match all categories.",
    )
    memory_id: Optional[str] = Field(
        default=None,
        description="UUID of the memory entry to delete. Required for 'delete'.",
    )


class UserMemoryTool(BaseTool):
    """Tool allowing agents to store, recall, list, and delete long-term user memories."""

    name: str = "manage_user_memory"
    description: str = (
        "Manage long-term user memories, preferences, instructions, and facts. "
        "Use this tool when the user asks you to remember something, update their preferences, "
        "recall past facts, or forget information."
    )
    args_schema: Type[BaseModel] = MemoryInput

    def _parse_category(self, cat_str: Optional[str]) -> MemoryCategory:
        if not cat_str:
            return MemoryCategory.FACT
        try:
            return MemoryCategory(cat_str.lower().strip())
        except ValueError:
            return MemoryCategory.FACT

    def _run(
        self,
        action: MemoryAction,
        user_id: str,
        key: Optional[str] = None,
        value: Optional[str] = None,
        query: Optional[str] = None,
        category: Optional[str] = None,
        memory_id: Optional[str] = None,
    ) -> str:
        """Synchronous wrapper."""
        import asyncio
        return asyncio.run(
            self._arun(
                action=action,
                user_id=user_id,
                key=key,
                value=value,
                query=query,
                category=category,
                memory_id=memory_id,
            )
        )

    async def _arun(
        self,
        action: MemoryAction,
        user_id: str,
        key: Optional[str] = None,
        value: Optional[str] = None,
        query: Optional[str] = None,
        category: Optional[str] = None,
        memory_id: Optional[str] = None,
    ) -> str:
        """Asynchronously manage long-term user memory."""
        manager = get_long_term_memory_manager()
        clean_user_id = user_id.strip()

        try:
            if action == MemoryAction.STORE:
                if not key or not value:
                    return "Error: Both 'key' and 'value' parameters are required to store a memory."
                mem_cat = self._parse_category(category)
                memory = await manager.store_memory(
                    user_id=clean_user_id,
                    key=key,
                    value=value,
                    category=mem_cat,
                )
                return f"Successfully saved memory [{memory.category.value}] '{memory.key}': '{memory.value}' (ID: {memory.id})"

            elif action == MemoryAction.RECALL:
                search_q = query or key or ""
                if not search_q:
                    return "Error: 'query' or 'key' parameter is required to search memories."
                mem_cat = self._parse_category(category) if category and category != "all" else None
                results = await manager.search_memories(
                    user_id=clean_user_id,
                    query=search_q,
                    top_k=5,
                    category=mem_cat,
                )
                if not results:
                    return f"No memories found matching query '{search_q}' for user '{clean_user_id}'."
                lines = [f"Found {len(results)} relevant memories:"]
                for r in results:
                    m = r.memory
                    lines.append(f"- [{m.category.value}] {m.key}: {m.value} (ID: {m.id}, relevance: {r.score:.2f})")
                return "\n".join(lines)

            elif action == MemoryAction.LIST:
                mem_cat = self._parse_category(category) if category and category != "all" else None
                memories = await manager.list_memories(clean_user_id, category=mem_cat)
                if not memories:
                    return f"No stored memories found for user '{clean_user_id}'."
                lines = [f"Stored memories for user '{clean_user_id}' ({len(memories)} total):"]
                for m in memories:
                    lines.append(f"- [{m.category.value}] {m.key}: {m.value} (ID: {m.id})")
                return "\n".join(lines)

            elif action == MemoryAction.DELETE:
                if not memory_id:
                    return "Error: 'memory_id' parameter is required to delete a memory."
                deleted = await manager.delete_memory(clean_user_id, memory_id)
                if deleted:
                    return f"Successfully deleted memory with ID '{memory_id}'."
                return f"Memory with ID '{memory_id}' not found or does not belong to user '{clean_user_id}'."

            return f"Error: Unknown memory action '{action}'."

        except Exception as e:
            logger.error(f"Error in UserMemoryTool: {e}", exc_info=True)
            return f"Memory tool error: {str(e)}"


user_memory_tool = UserMemoryTool()
