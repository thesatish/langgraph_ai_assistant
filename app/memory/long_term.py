"""Long-Term Memory Manager with SQLite persistent storage, ChromaDB semantic search, and strict tenant isolation."""

import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional
import uuid

from langchain_core.documents import Document

from app.config.settings import get_settings
from app.core.exceptions import AppException
from app.core.logging import logger
from app.embeddings.factory import get_embedding_factory
from app.memory.schemas import MemoryCategory, MemorySearchResult, UserMemory
from app.vector_store.chroma import ChromaVectorStore


class LongTermMemoryError(AppException):
    """Exception raised for long-term memory persistence or search failures."""
    def __init__(self, message: str, details: Optional[dict] = None) -> None:
        super().__init__(message=message, status_code=500, details=details)


class LongTermMemoryManager:
    """Manages persistent facts, preferences, and semantic retrieval for user profiles with cross-tenant isolation."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        chroma_store: Optional[ChromaVectorStore] = None,
    ) -> None:
        settings = get_settings()
        self.db_path = db_path or "./data/app.db"
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

        if chroma_store is not None:
            self._vector_store = chroma_store
        else:
            try:
                embeddings = get_embedding_factory().create_embeddings()
                self._vector_store = ChromaVectorStore(
                    collection_name="user_long_term_memories",
                    persist_directory=settings.CHROMA_PERSIST_DIRECTORY,
                    embeddings=embeddings,
                )
            except Exception as e:
                logger.warning(f"Could not initialize ChromaVectorStore for long-term memory: {e}. Vector search will use SQLite keyword fallback.")
                self._vector_store = None

    def _init_sqlite(self) -> None:
        """Create user_long_term_memories table if not exists."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_long_term_memories (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    metadata TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, key)
                )
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_user_memories_user_id
                ON user_long_term_memories(user_id)
            """)
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_user_memories_category
                ON user_long_term_memories(user_id, category)
            """)
            conn.commit()

    async def store_memory(
        self,
        user_id: str,
        key: str,
        value: str,
        category: MemoryCategory = MemoryCategory.FACT,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> UserMemory:
        """Store or update a user fact or preference with strict tenant isolation."""
        clean_user_id = str(user_id).strip()
        clean_key = str(key).strip().lower()
        clean_value = str(value).strip()
        meta_dict = metadata or {}

        existing = await self.get_memory_by_key(clean_user_id, clean_key)
        if existing:
            memory = await self.update_memory(
                user_id=clean_user_id,
                memory_id=existing.id,
                new_value=clean_value,
                category=category,
                metadata=meta_dict,
            )
            if memory:
                return memory

        # Create new record
        memory_id = str(uuid.uuid4())
        memory = UserMemory(
            id=memory_id,
            user_id=clean_user_id,
            category=category,
            key=clean_key,
            value=clean_value,
            metadata=meta_dict,
        )

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO user_long_term_memories (id, user_id, category, key, value, metadata, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory.id,
                    memory.user_id,
                    memory.category.value,
                    memory.key,
                    memory.value,
                    json.dumps(memory.metadata),
                    memory.created_at,
                    memory.updated_at,
                ),
            )
            conn.commit()

        # Index in ChromaDB for semantic search
        if self._vector_store:
            try:
                doc = Document(
                    page_content=f"{memory.key}: {memory.value}",
                    metadata={
                        "memory_id": memory.id,
                        "user_id": memory.user_id,
                        "category": memory.category.value,
                        "key": memory.key,
                    },
                )
                await self._vector_store.add_documents([doc], ids=[memory.id])
            except Exception as e:
                logger.warning(f"Failed to index memory into ChromaDB: {e}")

        logger.info(f"Stored long-term memory for user '{clean_user_id}': [{memory.category.value}] {clean_key}")
        return memory

    async def get_memory_by_id(self, user_id: str, memory_id: str) -> Optional[UserMemory]:
        """Fetch specific memory guaranteeing tenant isolation."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, user_id, category, key, value, metadata, created_at, updated_at
                FROM user_long_term_memories
                WHERE id = ? AND user_id = ?
                """,
                (memory_id, user_id),
            )
            row = cursor.fetchone()
            if row:
                return UserMemory(
                    id=row[0],
                    user_id=row[1],
                    category=MemoryCategory(row[2]),
                    key=row[3],
                    value=row[4],
                    metadata=json.loads(row[5]) if row[5] else {},
                    created_at=row[6],
                    updated_at=row[7],
                )
        return None

    async def get_memory_by_key(self, user_id: str, key: str) -> Optional[UserMemory]:
        """Fetch memory by its key for a specific user."""
        clean_key = key.strip().lower()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, user_id, category, key, value, metadata, created_at, updated_at
                FROM user_long_term_memories
                WHERE user_id = ? AND key = ?
                """,
                (user_id, clean_key),
            )
            row = cursor.fetchone()
            if row:
                return UserMemory(
                    id=row[0],
                    user_id=row[1],
                    category=MemoryCategory(row[2]),
                    key=row[3],
                    value=row[4],
                    metadata=json.loads(row[5]) if row[5] else {},
                    created_at=row[6],
                    updated_at=row[7],
                )
        return None

    async def list_memories(
        self,
        user_id: str,
        category: Optional[MemoryCategory] = None,
    ) -> List[UserMemory]:
        """List all memories for a user, optionally filtered by category."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            if category:
                cursor.execute(
                    """
                    SELECT id, user_id, category, key, value, metadata, created_at, updated_at
                    FROM user_long_term_memories
                    WHERE user_id = ? AND category = ?
                    ORDER BY updated_at DESC
                    """,
                    (user_id, category.value),
                )
            else:
                cursor.execute(
                    """
                    SELECT id, user_id, category, key, value, metadata, created_at, updated_at
                    FROM user_long_term_memories
                    WHERE user_id = ?
                    ORDER BY updated_at DESC
                    """,
                    (user_id,),
                )
            rows = cursor.fetchall()

        return [
            UserMemory(
                id=r[0],
                user_id=r[1],
                category=MemoryCategory(r[2]),
                key=r[3],
                value=r[4],
                metadata=json.loads(r[5]) if r[5] else {},
                created_at=r[6],
                updated_at=r[7],
            )
            for r in rows
        ]

    async def update_memory(
        self,
        user_id: str,
        memory_id: str,
        new_value: str,
        category: Optional[MemoryCategory] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[UserMemory]:
        """Update existing memory content while enforcing tenant isolation."""
        existing = await self.get_memory_by_id(user_id, memory_id)
        if not existing:
            return None

        updated_cat = category or existing.category
        meta_dict = metadata if metadata is not None else existing.metadata
        from datetime import datetime, timezone
        now_iso = datetime.now(timezone.utc).isoformat()

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                UPDATE user_long_term_memories
                SET value = ?, category = ?, metadata = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (new_value, updated_cat.value, json.dumps(meta_dict), now_iso, memory_id, user_id),
            )
            conn.commit()

        updated_memory = UserMemory(
            id=memory_id,
            user_id=user_id,
            category=updated_cat,
            key=existing.key,
            value=new_value,
            metadata=meta_dict,
            created_at=existing.created_at,
            updated_at=now_iso,
        )

        # Update ChromaDB
        if self._vector_store:
            try:
                doc = Document(
                    page_content=f"{updated_memory.key}: {updated_memory.value}",
                    metadata={
                        "memory_id": updated_memory.id,
                        "user_id": updated_memory.user_id,
                        "category": updated_memory.category.value,
                        "key": updated_memory.key,
                    },
                )
                await self._vector_store.add_documents([doc], ids=[memory_id])
            except Exception as e:
                logger.warning(f"Failed to update memory in ChromaDB: {e}")

        logger.info(f"Updated long-term memory '{memory_id}' for user '{user_id}'")
        return updated_memory

    async def delete_memory(self, user_id: str, memory_id: str) -> bool:
        """Delete a memory from SQLite and ChromaDB, scoped by user_id."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "DELETE FROM user_long_term_memories WHERE id = ? AND user_id = ?",
                (memory_id, user_id),
            )
            deleted_count = cursor.rowcount
            conn.commit()

        if deleted_count == 0:
            return False

        if self._vector_store:
            try:
                await self._vector_store.delete_documents([memory_id])
            except Exception as e:
                logger.warning(f"Failed to delete memory from ChromaDB: {e}")

        logger.info(f"Deleted memory '{memory_id}' for user '{user_id}'")
        return True

    async def search_memories(
        self,
        user_id: str,
        query: str,
        top_k: int = 5,
        category: Optional[MemoryCategory] = None,
    ) -> List[MemorySearchResult]:
        """Perform semantic retrieval of user memories with strict user_id filtering."""
        clean_user_id = str(user_id).strip()
        results: List[MemorySearchResult] = []

        if self._vector_store:
            try:
                # Metadata filter enforcing user isolation
                filter_dict: Dict[str, Any] = {"user_id": clean_user_id}
                if category:
                    filter_dict = {
                        "$and": [
                            {"user_id": clean_user_id},
                            {"category": category.value},
                        ]
                    }

                search_docs = await self._vector_store.similarity_search_with_score(
                    query=query,
                    k=top_k,
                    filters=filter_dict,
                )

                for doc, score in search_docs:
                    mem_id = doc.metadata.get("memory_id")
                    if mem_id:
                        mem = await self.get_memory_by_id(clean_user_id, mem_id)
                        if mem:
                            # Cosine distance to similarity: normalized
                            similarity = max(0.0, 1.0 - score) if score <= 1.0 else 1.0 / (1.0 + score)
                            results.append(MemorySearchResult(memory=mem, score=similarity))

                if results:
                    return results
            except Exception as e:
                logger.warning(f"Vector search failed for user memories ({e}). Falling back to keyword search.")

        # Keyword and exact match fallback in SQLite
        tokens = query.lower().split()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            query_sql = """
                SELECT id, user_id, category, key, value, metadata, created_at, updated_at
                FROM user_long_term_memories
                WHERE user_id = ?
            """
            params: List[Any] = [clean_user_id]
            if category:
                query_sql += " AND category = ?"
                params.append(category.value)

            cursor.execute(query_sql, params)
            rows = cursor.fetchall()

            for r in rows:
                key_text = r[3].lower()
                val_text = r[4].lower()
                # Simple relevance scoring based on token match
                match_count = sum(1 for t in tokens if t in key_text or t in val_text)
                if match_count > 0 or not tokens:
                    mem = UserMemory(
                        id=r[0],
                        user_id=r[1],
                        category=MemoryCategory(r[2]),
                        key=r[3],
                        value=r[4],
                        metadata=json.loads(r[5]) if r[5] else {},
                        created_at=r[6],
                        updated_at=r[7],
                    )
                    results.append(MemorySearchResult(memory=mem, score=float(match_count)))

        results.sort(key=lambda x: x.score, reverse=True)
        return results[:top_k]

    async def clear_user_memories(self, user_id: str) -> int:
        """Clear all memories belonging to a user."""
        all_memories = await self.list_memories(user_id)
        if not all_memories:
            return 0

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM user_long_term_memories WHERE user_id = ?", (user_id,))
            deleted = cursor.rowcount
            conn.commit()

        if self._vector_store:
            try:
                ids = [m.id for m in all_memories]
                await self._vector_store.delete_documents(ids)
            except Exception as e:
                logger.warning(f"Failed to clear memories from ChromaDB: {e}")

        logger.info(f"Cleared {deleted} memories for user '{user_id}'")
        return deleted


_default_long_term_manager: Optional[LongTermMemoryManager] = None


def get_long_term_memory_manager() -> LongTermMemoryManager:
    """Retrieve singleton LongTermMemoryManager."""
    global _default_long_term_manager
    if _default_long_term_manager is None:
        _default_long_term_manager = LongTermMemoryManager()
    return _default_long_term_manager
