"""ChromaDB implementation of BaseVectorStore for persistent document embedding search."""

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.config.settings import get_settings
from app.core.exceptions import AppException
from app.core.logging import logger
from app.embeddings.factory import get_embedding_factory
from app.vector_store.base import BaseVectorStore


class ChromaVectorStoreError(AppException):
    """Exception raised by ChromaDB vector store operations."""
    def __init__(self, message: str, details: Optional[dict] = None) -> None:
        super().__init__(message=message, status_code=500, details=details)


class ChromaVectorStore(BaseVectorStore):
    """Production ChromaDB adapter implementing BaseVectorStore interface."""

    def __init__(
        self,
        collection_name: str = "ai_research_documents",
        persist_directory: Optional[str] = None,
        embeddings: Optional[Embeddings] = None,
    ) -> None:
        settings = get_settings()
        self.collection_name = collection_name
        self.persist_directory = persist_directory or settings.CHROMA_PERSIST_DIRECTORY

        # Ensure persist directory exists
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        # Resolve embeddings
        if embeddings is None:
            embedding_factory = get_embedding_factory()
            self.embeddings = embedding_factory.create_embeddings()
        else:
            self.embeddings = embeddings

        # Initialize underlying LangChain Chroma instance
        try:
            self._store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
            )
            logger.info(
                f"Initialized ChromaVectorStore: collection='{self.collection_name}', dir='{self.persist_directory}'"
            )
        except Exception as e:
            logger.error(f"Failed to initialize ChromaVectorStore: {e}", exc_info=True)
            raise ChromaVectorStoreError(f"ChromaDB initialization failed: {e}")

    async def add_documents(
        self,
        documents: List[Document],
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Index documents asynchronously into ChromaDB."""
        if not documents:
            return []
        try:
            loop = asyncio.get_running_loop()
            added_ids = await loop.run_in_executor(
                None, lambda: self._store.add_documents(documents=documents, ids=ids, **kwargs)
            )
            logger.info(f"Indexed {len(added_ids)} chunk(s) into Chroma collection '{self.collection_name}'.")
            return added_ids
        except Exception as e:
            logger.error(f"Failed to add documents to ChromaDB: {e}", exc_info=True)
            raise ChromaVectorStoreError(f"Failed to add documents: {e}")

    async def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filters: Optional[Dict[str, Any]] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[tuple[Document, float]]:
        """Perform semantic similarity search returning documents and distance scores."""
        active_filter = filter if filter is not None else filters
        try:
            loop = asyncio.get_running_loop()
            results = await loop.run_in_executor(
                None,
                lambda: self._store.similarity_search_with_score(
                    query=query, k=k, filter=active_filter, **kwargs
                ),
            )
            return results
        except Exception as e:
            logger.error(f"Similarity search failed in ChromaDB: {e}", exc_info=True)
            raise ChromaVectorStoreError(f"Similarity search failed: {e}")

    async def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filters: Optional[Dict[str, Any]] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform Maximal Marginal Relevance (MMR) search for diversity."""
        active_filter = filter if filter is not None else filters
        try:
            loop = asyncio.get_running_loop()
            results = await loop.run_in_executor(
                None,
                lambda: self._store.max_marginal_relevance_search(
                    query=query,
                    k=k,
                    fetch_k=fetch_k,
                    lambda_mult=lambda_mult,
                    filter=active_filter,
                    **kwargs,
                ),
            )
            return results
        except Exception as e:
            logger.error(f"MMR search failed in ChromaDB: {e}", exc_info=True)
            raise ChromaVectorStoreError(f"MMR search failed: {e}")

    async def delete_documents(self, ids: List[str]) -> bool:
        """Delete specific chunks by ID."""
        if not ids:
            return True
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, lambda: self._store.delete(ids=ids))
            logger.info(f"Deleted {len(ids)} chunk(s) by ID from ChromaDB.")
            return True
        except Exception as e:
            logger.error(f"Failed to delete chunk IDs from ChromaDB: {e}", exc_info=True)
            raise ChromaVectorStoreError(f"Deletion failed: {e}")

    async def delete_by_document_id(self, document_id: str) -> bool:
        """Delete all chunks belonging to a specific parent document ID."""
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                lambda: self._store._collection.delete(where={"document_id": document_id}),
            )
            logger.info(f"Deleted all vector embeddings for document_id='{document_id}'.")
            return True
        except Exception as e:
            logger.error(f"Failed to delete document '{document_id}' from ChromaDB: {e}", exc_info=True)
            raise ChromaVectorStoreError(f"Failed to delete document: {e}")

    async def get_document_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """Retrieve all indexed chunks and metadata for a specific document ID."""
        try:
            loop = asyncio.get_running_loop()
            data = await loop.run_in_executor(
                None,
                lambda: self._store.get(where={"document_id": document_id}),
            )
            chunks = []
            for i, chunk_id in enumerate(data.get("ids", [])):
                chunks.append({
                    "id": chunk_id,
                    "content": data["documents"][i] if "documents" in data else "",
                    "metadata": data["metadatas"][i] if "metadatas" in data else {},
                })
            return chunks
        except Exception as e:
            logger.error(f"Failed to retrieve chunks for document '{document_id}': {e}", exc_info=True)
            raise ChromaVectorStoreError(f"Chunk retrieval failed: {e}")


_default_chroma_store: Optional[ChromaVectorStore] = None


def get_vector_store() -> ChromaVectorStore:
    """Dependency injection helper returning singleton ChromaVectorStore."""
    global _default_chroma_store
    if _default_chroma_store is None:
        _default_chroma_store = ChromaVectorStore()
    return _default_chroma_store
