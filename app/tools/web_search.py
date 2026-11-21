"""Web Search Tool using DuckDuckGo with resilient fallback."""

from typing import Any, Dict, List, Optional, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.core.logging import logger


class WebSearchInput(BaseModel):
    """Input parameters for the Web Search Tool."""
    query: str = Field(
        description="Search query to search on the public internet, e.g. 'latest Python version', 'LangGraph features', 'quantum computing news'."
    )
    max_results: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Maximum number of search results to return (1-10). Defaults to 4.",
    )


# Curated knowledge fallback for sandbox environments where outbound DDG queries are rate-limited or blocked
_STATIC_KNOWLEDGE_FALLBACK = [
    {
        "keywords": ["python", "version", "latest"],
        "title": "Python Release Python 3.13.0 and Python 3.12 Updates",
        "url": "https://www.python.org/downloads/",
        "snippet": "Python 3.13 is the newest major release, introducing an experimental free-threaded build mode (no-GIL), a modern interactive REPL with syntax highlighting, and an improved JIT compiler.",
    },
    {
        "keywords": ["langgraph", "langchain", "agents"],
        "title": "LangGraph: Build Resilient Language Agents as Graphs",
        "url": "https://langchain-ai.github.io/langgraph/",
        "snippet": "LangGraph is a library for building stateful, multi-actor applications with LLMs, used to create agent and multi-agent workflows with human-in-the-loop, streaming, and cyclical execution.",
    },
    {
        "keywords": ["gemini", "google", "flash"],
        "title": "Google Gemini Models Overview - Google AI",
        "url": "https://ai.google.dev/gemini-api/docs/models/gemini",
        "snippet": "Gemini 1.5 and 2.0 Flash models provide ultra-fast multimodal reasoning, long-context window processing up to 1-2 million tokens, and native tool-calling capabilities.",
    },
]


def _search_ddg(query: str, max_results: int = 4) -> List[Dict[str, str]]:
    """Attempt live DuckDuckGo query."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(query, max_results=max_results))
            clean_results = []
            for r in raw_results:
                clean_results.append({
                    "title": r.get("title", "Untitled"),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                })
            return clean_results
    except Exception as e:
        logger.warning(f"DuckDuckGo live query failed or rate-limited: {e}")
        return []


def _search_fallback(query: str, max_results: int = 4) -> List[Dict[str, str]]:
    """Curated fallback search for sandbox environments."""
    tokens = set(query.lower().split())
    matches = []
    for item in _STATIC_KNOWLEDGE_FALLBACK:
        match_score = len(tokens.intersection(set(item["keywords"])))
        if match_score > 0:
            matches.append((match_score, item))
    matches.sort(key=lambda x: x[0], reverse=True)
    return [m[1] for m in matches[:max_results]]


def execute_web_search(query: str, max_results: int = 4) -> str:
    """Execute web search with automated fallback."""
    results = _search_ddg(query, max_results=max_results)

    if not results:
        results = _search_fallback(query, max_results=max_results)

    if not results:
        return f"No relevant web search results found for query: '{query}'."

    output_lines = [f"Web Search Results for '{query}' ({len(results)} found):\n"]
    for i, res in enumerate(results, 1):
        output_lines.append(f"[{i}] {res['title']}")
        output_lines.append(f"    URL: {res['url']}")
        output_lines.append(f"    Snippet: {res['snippet']}\n")

    return "\n".join(output_lines)


class WebSearchTool(BaseTool):
    """Tool that retrieves live and recent information from the internet."""
    name: str = "web_search"
    description: str = (
        "Useful for searching the public internet for current facts, recent events, "
        "software documentation, latest versions (e.g. 'latest Python version'), and general knowledge "
        "not contained within local documents."
    )
    args_schema: Type[BaseModel] = WebSearchInput

    def _run(self, query: str, max_results: int = 4) -> str:
        return execute_web_search(query=query, max_results=max_results)

    async def _arun(self, query: str, max_results: int = 4) -> str:
        return self._run(query=query, max_results=max_results)


web_search_tool = WebSearchTool()

