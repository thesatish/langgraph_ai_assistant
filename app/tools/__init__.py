"""Tool registry and built-in tools for the AI Research Assistant."""

from app.tools.calculator import calculator_tool
from app.tools.database_search import database_search_tool
from app.tools.datetime_tool import datetime_tool
from app.tools.document_search import document_search_tool
from app.tools.python_exec import python_execution_tool
from app.tools.registry import ToolRegistry, get_tool_registry
from app.tools.summarization import text_summarization_tool
from app.tools.weather import weather_tool
from app.tools.web_search import web_search_tool

__all__ = [
    "calculator_tool",
    "datetime_tool",
    "document_search_tool",
    "web_search_tool",
    "python_execution_tool",
    "weather_tool",
    "database_search_tool",
    "text_summarization_tool",
    "ToolRegistry",
    "get_tool_registry",
]
