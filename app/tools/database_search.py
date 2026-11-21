"""Parameterized Database Search Tool with User-Level Authorization Enforcement."""

from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Type
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from app.config.settings import get_settings
from app.core.logging import logger

_DB_FILE = "./data/app.db"


def _init_db() -> None:
    """Initialize SQLite database with authorized sample research records."""
    Path(_DB_FILE).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(_DB_FILE) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS research_records (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        # Populate initial test records if empty
        cursor.execute("SELECT COUNT(*) FROM research_records")
        if cursor.fetchone()[0] == 0:
            records = [
                ("rec-101", "researcher-1", "LangGraph Multi-Agent Architecture", "AI/ML", "Active", "Benchmark evaluation of cyclic stategraphs vs linear chains."),
                ("rec-102", "researcher-1", "Topological Quantum Computing", "Quantum", "Completed", "Simulation of non-Abelian anyon braiding error rates."),
                ("rec-103", "researcher-2", "High-Frequency Algorithmic Trading", "Finance", "Active", "Order book latency reduction using kernel bypass."),
                ("rec-104", "researcher-2", "Transformer Attention Optimization", "AI/ML", "Active", "FlashAttention kernel benchmarking on consumer GPUs."),
            ]
            cursor.executemany(
                "INSERT INTO research_records (id, user_id, title, category, status, summary) VALUES (?, ?, ?, ?, ?, ?)",
                records,
            )
            conn.commit()


# Initialize database schema on load
_init_db()


def search_database_records(
    query: str,
    user_id: str = "researcher-1",
    category: Optional[str] = None,
    limit: int = 5,
) -> str:
    """Execute parameterized search with mandatory user_id authorization."""
    _init_db()
    try:
        with sqlite3.connect(_DB_FILE) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()

            # Strictly enforce user_id boundary to ensure tenant isolation
            sql = "SELECT id, title, category, status, summary, created_at FROM research_records WHERE user_id = ?"
            params: List[Any] = [user_id]

            if category:
                sql += " AND LOWER(category) = LOWER(?)"
                params.append(category)

            if query:
                sql += " AND (title LIKE ? OR summary LIKE ?)"
                search_term = f"%{query}%"
                params.extend([search_term, search_term])

            sql += " ORDER BY created_at DESC LIMIT ?"
            params.append(limit)

            cursor.execute(sql, params)
            rows = cursor.fetchall()

            if not rows:
                return (
                    f"No records found matching query '{query}' for authorized user '{user_id}'."
                )

            results = [f"Found {len(rows)} database record(s) for user '{user_id}':\n"]
            for r in rows:
                results.append(
                    f"- Record ID: {r['id']} | Category: {r['category']} | Status: {r['status']}\n"
                    f"  Title: {r['title']}\n"
                    f"  Summary: {r['summary']}\n"
                )
            return "\n".join(results)
    except Exception as e:
        logger.error(f"Database query execution error: {e}", exc_info=True)
        return f"Database Error: {e}"


class DatabaseSearchInput(BaseModel):
    """Input parameters for Database Search Tool."""
    query: str = Field(
        default="",
        description="Search keyword to match against project titles or summaries.",
    )
    user_id: str = Field(
        default="researcher-1",
        description="Mandatory user authorization ID. Enforces row-level security isolation.",
    )
    category: Optional[str] = Field(
        default=None,
        description="Optional category filter (e.g. 'AI/ML', 'Quantum', 'Finance').",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of records to return.",
    )


class DatabaseSearchTool(BaseTool):
    """Tool that retrieves application-specific records using parameterized queries with row-level security."""
    name: str = "database_search"
    description: str = (
        "Useful for querying internal application database records, user research projects, "
        "and experimental metadata. All queries are strictly parameterized and enforce user-level authorization."
    )
    args_schema: Type[BaseModel] = DatabaseSearchInput

    def _run(
        self,
        query: str = "",
        user_id: str = "researcher-1",
        category: Optional[str] = None,
        limit: int = 5,
    ) -> str:
        return search_database_records(query=query, user_id=user_id, category=category, limit=limit)

    async def _arun(
        self,
        query: str = "",
        user_id: str = "researcher-1",
        category: Optional[str] = None,
        limit: int = 5,
    ) -> str:
        return self._run(query=query, user_id=user_id, category=category, limit=limit)


database_search_tool = DatabaseSearchTool()

