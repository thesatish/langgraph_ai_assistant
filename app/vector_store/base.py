"""Vector store abstraction interface for interchangeable backends (ChromaDB, MongoDB Atlas, etc.)."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from langchain_core.documents import Document


class BaseVectorStore(ABC):
    """Abstract interface defining required contract for vector database backends."""

    @abstractmethod
    async def add_documents(
        self,
        documents: List[Document],
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Index documents into the vector store."""
        pass

    @abstractmethod
    async def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filters: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[tuple[Document, float]]:
        """Search for documents most similar to query, returning documents and distance scores."""
        pass

    @abstractmethod
    async def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filters: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Document]:
        """Perform Maximal Marginal Relevance (MMR) search for diversity."""
        pass

    @abstractmethod
    async def delete_documents(self, ids: List[str]) -> bool:
        """Delete documents from the index by IDs."""
        pass

    @abstractmethod
    async def delete_by_document_id(self, document_id: str) -> bool:
        """Delete all chunk embeddings belonging to a specific parent document ID."""
        pass

