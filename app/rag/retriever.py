"""RAG Service for document ingestion, semantic retrieval, citations, and grounded answer synthesis."""

import re
from typing import Any, Dict, List, Optional, Union
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.exceptions import AppException
from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.rag.pdf_processor import PDFProcessor
from app.rag.schemas import IngestionResult, RAGSearchResult, RetrievedChunk
from app.vector_store.chroma import ChromaVectorStore, get_vector_store


class RAGError(AppException):
    """Exception raised by RAG retrieval or ingestion operations."""
    def __init__(self, message: str, details: Optional[dict] = None) -> None:
        super().__init__(message=message, status_code=500, details=details)


RAG_SYSTEM_PROMPT = """You are an expert AI Research Assistant.
Answer the user's question using ONLY the retrieved document passages provided below.
Rules:
1. Ground your answers strictly in the provided context.
2. For every factual claim, cite the source filename and page number in the format: [Source: <filename>, Page: <page>].
3. If the context does not contain sufficient information to answer the question, clearly state:
   "The uploaded documents do not contain sufficient information to answer this question."
4. Never speculate, assume, or fabricate document citations.
"""


class RAGService:
    """End-to-end RAG orchestrator for document indexing, retrieval, and grounded QA."""

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        pdf_processor: Optional[PDFProcessor] = None,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.pdf_processor = pdf_processor or PDFProcessor()

    async def ingest_pdf(
        self,
        source: Union[str, bytes],
        document_id: str,
        filename: str,
        user_id: Optional[str] = None,
    ) -> IngestionResult:
        """Process a PDF and index its chunks into the vector store."""
        try:
            chunks = self.pdf_processor.process_pdf(
                source=source,
                document_id=document_id,
                filename=filename,
                user_id=user_id,
            )
            chunk_ids = await self.vector_store.add_documents(chunks)
            total_pages = max([c.metadata.get("total_pages", 1) for c in chunks]) if chunks else 0

            logger.info(
                f"Successfully ingested '{filename}' (ID: {document_id}): {len(chunks)} chunk(s) across {total_pages} page(s)."
            )
            return IngestionResult(
                document_id=document_id,
                filename=filename,
                total_pages=total_pages,
                total_chunks=len(chunks),
                chunk_ids=chunk_ids,
                status="success",
            )
        except Exception as e:
            logger.error(f"Failed to ingest PDF '{filename}': {e}", exc_info=True)
            raise RAGError(f"PDF ingestion failed for '{filename}': {e}")

    def _build_filter(
        self,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Construct Chroma metadata filter dictionary."""
        conditions: List[Dict[str, Any]] = []

        if document_ids:
            if len(document_ids) == 1:
                conditions.append({"document_id": document_ids[0]})
            else:
                conditions.append({"document_id": {"$in": document_ids}})

        if user_id:
            conditions.append({"user_id": user_id})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    async def retrieve_chunks(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        k: int = 4,
        use_mmr: bool = False,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
    ) -> RAGSearchResult:
        """Retrieve relevant document passages using similarity search or MMR."""
        filters = self._build_filter(document_ids=document_ids, user_id=user_id)
        retrieved_chunks: List[RetrievedChunk] = []

        if use_mmr:
            strategy = "mmr"
            docs = await self.vector_store.max_marginal_relevance_search(
                query=query,
                k=k,
                fetch_k=fetch_k,
                lambda_mult=lambda_mult,
                filters=filters,
            )
            for i, doc in enumerate(docs):
                meta = doc.metadata or {}
                retrieved_chunks.append(
                    RetrievedChunk(
                        chunk_id=meta.get("chunk_id", f"mmr-{i}"),
                        content=doc.page_content,
                        document_id=meta.get("document_id", "unknown"),
                        filename=meta.get("filename", "unknown"),
                        page_number=int(meta.get("page_number", meta.get("page", 1))),
                        score=1.0,
                        metadata=meta,
                    )
                )
        else:
            strategy = "similarity"
            results = await self.vector_store.similarity_search_with_score(
                query=query,
                k=k,
                filters=filters,
            )
            for doc, score in results:
                meta = doc.metadata or {}
                retrieved_chunks.append(
                    RetrievedChunk(
                        chunk_id=meta.get("chunk_id", f"sim-{len(retrieved_chunks)}"),
                        content=doc.page_content,
                        document_id=meta.get("document_id", "unknown"),
                        filename=meta.get("filename", "unknown"),
                        page_number=int(meta.get("page_number", meta.get("page", 1))),
                        score=float(score),
                        metadata=meta,
                    )
                )

        logger.info(
            f"RAG retrieved {len(retrieved_chunks)} chunk(s) for query: '{query[:60]}' (strategy={strategy})"
        )
        return RAGSearchResult(
            query=query,
            chunks=retrieved_chunks,
            total_found=len(retrieved_chunks),
            retrieval_strategy=strategy,
        )

    def format_context_with_citations(self, chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks into a cited context block."""
        if not chunks:
            return "No relevant document passages were found."

        context_blocks = []
        for i, chunk in enumerate(chunks, 1):
            block = (
                f"[Passage {i}] [Source: {chunk.filename}, Page: {chunk.page_number}]\n"
                f"{chunk.content.strip()}"
            )
            context_blocks.append(block)

        return "\n\n---\n\n".join(context_blocks)

    async def answer_with_rag(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        k: int = 4,
        use_mmr: bool = False,
    ) -> Dict[str, Any]:
        """Perform full retrieval and grounded synthesis."""
        search_result = await self.retrieve_chunks(
            query=query,
            document_ids=document_ids,
            user_id=user_id,
            k=k,
            use_mmr=use_mmr,
        )

        if not search_result.chunks:
            return {
                "answer": "The uploaded documents do not contain sufficient information to answer this question.",
                "sources": [],
                "chunks": [],
            }

        context_str = self.format_context_with_citations(search_result.chunks)
        prompt = (
            f"Retrieved Document Passages:\n\n{context_str}\n\n"
            f"Question: {query}\n\n"
            "Provide a grounded, cited answer using the instructions above."
        )

        llm = get_llm_factory().create_resilient_llm()
        messages = [
            SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]

        response = await llm.ainvoke(messages)
        # Strip thinking tokens if present
        raw_answer = response.content if hasattr(response, "content") else str(response)
        clean_answer = re.sub(r"<think>.*?</think>\s*", "", raw_answer, flags=re.DOTALL).strip()

        # Build unique sources list
        sources = []
        seen = set()
        for chunk in search_result.chunks:
            src_key = (chunk.filename, chunk.page_number)
            if src_key not in seen:
                seen.add(src_key)
                sources.append({
                    "document_id": chunk.document_id,
                    "filename": chunk.filename,
                    "page_number": chunk.page_number,
                })

        return {
            "answer": clean_answer,
            "sources": sources,
            "chunks": [c.model_dump() for c in search_result.chunks],
        }

    async def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        return await self.vector_store.delete_by_document_id(document_id)

    async def replace_document(
        self,
        source: Union[str, bytes],
        document_id: str,
        filename: str,
        user_id: Optional[str] = None,
    ) -> IngestionResult:
        """Replace an existing document by purging its vectors and re-indexing."""
        await self.delete_document(document_id)
        return await self.ingest_pdf(
            source=source,
            document_id=document_id,
            filename=filename,
            user_id=user_id,
        )


_default_rag_service: Optional[RAGService] = None


def get_rag_service() -> RAGService:
    """Dependency injection helper returning singleton RAGService."""
    global _default_rag_service
    if _default_rag_service is None:
        _default_rag_service = RAGService()
    return _default_rag_service
