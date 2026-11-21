"""FastAPI dependency injection, authentication, and service locators."""

import hashlib
import json
from pathlib import Path
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from fastapi import Header, HTTPException, Query, status
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph

from app.agent.builder import create_agent_graph
from app.config.settings import get_settings
from app.core.exceptions import AppException
from app.core.logging import logger
from app.evaluation.service import EvaluationService, get_evaluation_service
from app.hitl.service import HITLService, get_hitl_service
from app.memory.service import MemoryService, get_memory_service
from app.multi_agent.service import MultiAgentService, get_multi_agent_service
from app.observability.service import ObservabilityService, get_observability_service
from app.rag.pdf_processor import PDFProcessor
from app.streaming.service import StreamingService, get_streaming_service
from app.vector_store.chroma import ChromaVectorStore, get_vector_store

APP_DB_PATH = "./data/app.db"


def _get_db_connection() -> sqlite3.Connection:
    Path(APP_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(APP_DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_api_databases() -> None:
    """Ensure database tables for users and uploaded documents exist."""
    conn = _get_db_connection()
    cursor = conn.cursor()
    # Users table
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT,
            token TEXT,
            created_at TEXT NOT NULL
        )
        """
    )
    # Uploaded documents catalog
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS uploaded_documents (
            document_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            file_size_bytes INTEGER NOT NULL,
            total_pages INTEGER NOT NULL,
            total_chunks INTEGER NOT NULL,
            user_id TEXT NOT NULL,
            uploaded_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


class DocumentCatalogManager:
    """Manages metadata records for uploaded documents."""

    @staticmethod
    def add_document(
        document_id: str,
        filename: str,
        file_size_bytes: int,
        total_pages: int,
        total_chunks: int,
        user_id: str,
    ) -> Dict[str, Any]:
        uploaded_at = datetime.now(timezone.utc).isoformat()
        conn = _get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO uploaded_documents
            (document_id, filename, file_size_bytes, total_pages, total_chunks, user_id, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                filename,
                file_size_bytes,
                total_pages,
                total_chunks,
                user_id,
                uploaded_at,
            ),
        )
        conn.commit()
        conn.close()
        return {
            "document_id": document_id,
            "filename": filename,
            "file_size_bytes": file_size_bytes,
            "total_pages": total_pages,
            "total_chunks": total_chunks,
            "user_id": user_id,
            "uploaded_at": uploaded_at,
        }

    @staticmethod
    def list_documents(user_id: str) -> List[Dict[str, Any]]:
        conn = _get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM uploaded_documents
            WHERE user_id = ?
            ORDER BY uploaded_at DESC
            """,
            (user_id,),
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    @staticmethod
    def get_document(document_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        conn = _get_db_connection()
        cursor = conn.cursor()
        if user_id:
            cursor.execute(
                "SELECT * FROM uploaded_documents WHERE document_id = ? AND user_id = ?",
                (document_id, user_id),
            )
        else:
            cursor.execute(
                "SELECT * FROM uploaded_documents WHERE document_id = ?",
                (document_id,),
            )
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None

    @staticmethod
    def delete_document(document_id: str, user_id: Optional[str] = None) -> bool:
        conn = _get_db_connection()
        cursor = conn.cursor()
        if user_id:
            cursor.execute(
                "DELETE FROM uploaded_documents WHERE document_id = ? AND user_id = ?",
                (document_id, user_id),
            )
        else:
            cursor.execute(
                "DELETE FROM uploaded_documents WHERE document_id = ?",
                (document_id,),
            )
        deleted = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return deleted


# ============================================================================
# Auth & User Dependencies
# ============================================================================

def get_current_user_id(
    authorization: Optional[str] = Header(None),
    x_user_id: Optional[str] = Header(None),
) -> str:
    """Resolve active user ID with multi-tenant headers or token verification.
    
    Defaults to 'default_user' when no auth header is provided to allow smooth API testing.
    """
    if x_user_id and x_user_id.strip():
        return x_user_id.strip()

    if authorization and authorization.strip():
        token = authorization.strip()
        if token.lower().startswith("bearer "):
            token = token[7:].strip()
        
        # Check token against users table
        try:
            conn = _get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT user_id FROM users WHERE token = ?", (token,))
            row = cursor.fetchone()
            conn.close()
            if row:
                return row["user_id"]
        except Exception:
            pass

        # If token is prefixed with user_ e.g. token_user_123
        if token.startswith("user_"):
            return token

    return "default_user"


# ============================================================================
# Graph & Service Singletons
# ============================================================================

_compiled_agent_graph: Optional[CompiledStateGraph] = None


def get_compiled_graph() -> CompiledStateGraph:
    """Dependency returning shared CompiledStateGraph with MemorySaver checkpointer."""
    global _compiled_agent_graph
    if _compiled_agent_graph is None:
        init_api_databases()
        checkpointer = MemorySaver()
        _compiled_agent_graph = create_agent_graph(checkpointer=checkpointer)
    return _compiled_agent_graph


def get_pdf_processor() -> PDFProcessor:
    """Dependency returning PDFProcessor."""
    return PDFProcessor()

