"""Centralized Tool Registry for LangGraph Agents."""

from functools import lru_cache
from typing import Dict, List, Optional
from langchain_core.tools import BaseTool

from app.core.logging import logger
from app.tools.calculator import calculator_tool
from app.tools.database_mutation import database_mutation_tool
from app.tools.database_search import database_search_tool
from app.tools.datetime_tool import datetime_tool
from app.tools.document_search import document_search_tool
from app.tools.email_tool import email_tool
from app.tools.external_action import external_action_tool
from app.tools.memory_tool import user_memory_tool
from app.tools.python_exec import python_execution_tool
from app.tools.summarization import text_summarization_tool
from app.tools.weather import weather_tool
from app.tools.web_search import web_search_tool


class ToolRegistry:
    """Registry maintaining available LangChain tools for agents and subgraphs."""

    def __init__(self) -> None:
        self._tools: Dict[str, BaseTool] = {}
        # Register all production tools
        self.register(calculator_tool)
        self.register(datetime_tool)
        self.register(document_search_tool)
        self.register(web_search_tool)
        self.register(python_execution_tool)
        self.register(weather_tool)
        self.register(database_search_tool)
        self.register(database_mutation_tool)
        self.register(email_tool)
        self.register(external_action_tool)
        self.register(text_summarization_tool)
        self.register(user_memory_tool)

    def register(self, tool: BaseTool) -> None:
        """Register a new tool into the registry."""
        if tool.name in self._tools:
            logger.warning(f"Overwriting existing tool registration: {tool.name}")
        self._tools[tool.name] = tool
        logger.debug(f"Registered tool: {tool.name}")

    def unregister(self, name: str) -> Optional[BaseTool]:
        """Remove a tool from the registry."""
        return self._tools.pop(name, None)

    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Retrieve a tool by name."""
        return self._tools.get(name)

    def get_all_tools(self) -> List[BaseTool]:
        """Get list of all registered tools."""
        return list(self._tools.values())

    def get_tool_names(self) -> List[str]:
        """Get list of registered tool names."""
        return list(self._tools.keys())


@lru_cache(maxsize=1)
def get_tool_registry() -> ToolRegistry:
    """Dependency injection helper returning singleton ToolRegistry."""
    return ToolRegistry()
