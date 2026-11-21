"""Maximal Marginal Relevance (MMR) Retriever for diverse context retrieval."""

from typing import Any, Dict, List, Optional
from app.core.logging import logger
from app.rag.advanced.metadata_filter import MetadataFilterBuilder
from app.rag.advanced.schemas import AdvancedRAGResult, RAGStrategy
from app.rag.schemas import RetrievedChunk
from app.vector_store.chroma import ChromaVectorStore, get_vector_store


class MMRRetriever:
    """Retrieves document passages maximizing marginal relevance and diversity."""

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.fetch_k = fetch_k
        self.lambda_mult = lambda_mult

    async def retrieve(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        k: int = 4,
        fetch_k: Optional[int] = None,
        lambda_mult: Optional[float] = None,
    ) -> AdvancedRAGResult:
        """Execute MMR retrieval."""
        effective_fetch_k = fetch_k or self.fetch_k
        effective_lambda = lambda_mult if lambda_mult is not None else self.lambda_mult
        filters = MetadataFilterBuilder.build_filter(document_ids=document_ids, user_id=user_id)

        docs = await self.vector_store.max_marginal_relevance_search(
            query=query,
            k=k,
            fetch_k=effective_fetch_k,
            lambda_mult=effective_lambda,
            filters=filters,
        )

        retrieved_chunks: List[RetrievedChunk] = []
        for i, doc in enumerate(docs):
            meta = doc.metadata or {}
            retrieved_chunks.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", f"mmr-{i}")),
                    content=doc.page_content,
                    document_id=str(meta.get("document_id", "unknown")),
                    filename=str(meta.get("filename", "unknown")),
                    page_number=int(meta.get("page_number", meta.get("page", 1))),
                    score=round(1.0 - (i * 0.05), 3),  # Descending rank proxy score
                    metadata=meta,
                )
            )

        logger.info(
            f"MMRRetriever: retrieved {len(retrieved_chunks)} diverse chunks for query: '{query[:50]}' (lambda={effective_lambda})"
        )
        return AdvancedRAGResult(
            query=query,
            strategy_used=RAGStrategy.MMR,
            chunks=retrieved_chunks,
            total_found=len(retrieved_chunks),
            applied_filters=filters,
            metadata={"fetch_k": effective_fetch_k, "lambda_mult": effective_lambda},
        )

