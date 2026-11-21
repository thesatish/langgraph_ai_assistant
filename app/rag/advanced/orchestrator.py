"""Unified Orchestrator and Facade for Advanced RAG Strategies."""

import re
from typing import Any, Dict, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.exceptions import AppException
from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.rag.advanced.compression import ContextualCompressor
from app.rag.advanced.crag import CorrectiveRAG
from app.rag.advanced.evaluation import RetrievalEvaluator
from app.rag.advanced.hybrid_search import HybridSearchRetriever
from app.rag.advanced.metadata_filter import MetadataFilterBuilder
from app.rag.advanced.mmr import MMRRetriever
from app.rag.advanced.multi_query import MultiQueryRetriever
from app.rag.advanced.parent_child import ParentChildRetriever
from app.rag.advanced.query_rewriter import QueryRewriter
from app.rag.advanced.reranker import DocumentReranker
from app.rag.advanced.schemas import (
    AdvancedRAGResult,
    RAGStrategy,
    RetrievalEvaluationMetrics,
)
from app.rag.advanced.self_query import SelfQueryRetriever
from app.rag.retriever import RAG_SYSTEM_PROMPT
from app.rag.schemas import RetrievedChunk
from app.vector_store.chroma import ChromaVectorStore, get_vector_store


class AdvancedRAGError(AppException):
    """Exception raised by advanced RAG retrieval or synthesis."""

    def __init__(self, message: str, details: Optional[dict] = None) -> None:
        super().__init__(message=message, status_code=500, details=details)


class AdvancedRAGOrchestrator:
    """Central facade providing access to all 12 Advanced RAG retrieval and synthesis pipelines."""

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        llm: Optional[Any] = None,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.llm = llm

        # Initialize modular strategy components
        self.query_rewriter = QueryRewriter(llm=llm)
        self.multi_query_retriever = MultiQueryRetriever(vector_store=self.vector_store, llm=llm)
        self.hybrid_retriever = HybridSearchRetriever(vector_store=self.vector_store)
        self.mmr_retriever = MMRRetriever(vector_store=self.vector_store)
        self.compressor = ContextualCompressor(llm=llm)
        self.reranker = DocumentReranker(llm=llm)
        self.parent_child_retriever = ParentChildRetriever(vector_store=self.vector_store)
        self.self_query_retriever = SelfQueryRetriever(vector_store=self.vector_store, llm=llm)
        self.crag = CorrectiveRAG(
            vector_store=self.vector_store,
            llm=llm,
            query_rewriter=self.query_rewriter,
        )
        self.evaluator = RetrievalEvaluator(llm=llm)

    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        return get_llm_factory().create_resilient_llm()

    @staticmethod
    def auto_select_strategy(query: str) -> RAGStrategy:
        """Intelligently inspect query to select the optimal retrieval strategy."""
        q_lower = query.lower()

        # Page-specific or metadata constraint cues
        if re.search(r"\b(?:page|pg\.?|document[-_]id|doc[-_]|\.pdf)\b", q_lower):
            return RAGStrategy.SELF_QUERY

        # Conversational or ambiguous phrasing
        if re.search(r"^(?:what about|tell me more|and the|how about it|in that case)\b", q_lower):
            return RAGStrategy.QUERY_REWRITE

        # Technical codes, exact acronyms, numbers, or camelCase
        if re.search(r"\b[A-Z0-9_\-]{4,}\b", query) or re.search(r"\b[a-z]+[A-Z]\w*\b", query):
            return RAGStrategy.HYBRID

        # Broad overview, comparison, or diverse topics
        if re.search(r"\b(?:compare|various|different|perspectives|comprehensive|overview)\b", q_lower):
            return RAGStrategy.MULTI_QUERY

        # Critical accuracy or verification queries
        if re.search(r"\b(?:verify|is it true|confirm|strict|accuracy)\b", q_lower):
            return RAGStrategy.CRAG

        return RAGStrategy.BASIC

    async def retrieve(
        self,
        query: str,
        strategy: RAGStrategy = RAGStrategy.BASIC,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        k: int = 4,
        conversation_history: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> AdvancedRAGResult:
        """Execute retrieval using the specified advanced RAG strategy."""
        try:
            if strategy == RAGStrategy.BASIC:
                filters = MetadataFilterBuilder.build_filter(
                    document_ids=document_ids, user_id=user_id
                )
                results = await self.vector_store.similarity_search_with_score(
                    query=query, k=k, filters=filters
                )
                chunks: List[RetrievedChunk] = []
                for i, (doc, score) in enumerate(results):
                    meta = doc.metadata or {}
                    chunks.append(
                        RetrievedChunk(
                            chunk_id=str(meta.get("chunk_id", f"basic-{i}")),
                            content=doc.page_content,
                            document_id=str(meta.get("document_id", "unknown")),
                            filename=str(meta.get("filename", "unknown")),
                            page_number=int(meta.get("page_number", meta.get("page", 1))),
                            score=float(score),
                            metadata=meta,
                        )
                    )
                return AdvancedRAGResult(
                    query=query,
                    strategy_used=RAGStrategy.BASIC,
                    chunks=chunks,
                    total_found=len(chunks),
                    applied_filters=filters,
                )

            elif strategy == RAGStrategy.MULTI_QUERY:
                return await self.multi_query_retriever.retrieve(
                    query=query, document_ids=document_ids, user_id=user_id, k=k
                )

            elif strategy == RAGStrategy.QUERY_REWRITE:
                rewritten = await self.query_rewriter.rewrite_query(
                    query=query, conversation_history=conversation_history
                )
                filters = MetadataFilterBuilder.build_filter(
                    document_ids=document_ids, user_id=user_id
                )
                results = await self.vector_store.similarity_search_with_score(
                    query=rewritten, k=k, filters=filters
                )
                chunks = [
                    RetrievedChunk(
                        chunk_id=str(doc.metadata.get("chunk_id", f"qr-{i}")),
                        content=doc.page_content,
                        document_id=str(doc.metadata.get("document_id", "unknown")),
                        filename=str(doc.metadata.get("filename", "unknown")),
                        page_number=int(doc.metadata.get("page_number", doc.metadata.get("page", 1))),
                        score=float(score),
                        metadata=doc.metadata,
                    )
                    for i, (doc, score) in enumerate(results)
                ]
                return AdvancedRAGResult(
                    query=rewritten,
                    original_query=query,
                    strategy_used=RAGStrategy.QUERY_REWRITE,
                    chunks=chunks,
                    total_found=len(chunks),
                    rewritten_queries=[rewritten],
                    applied_filters=filters,
                )

            elif strategy == RAGStrategy.HYBRID:
                return await self.hybrid_retriever.retrieve(
                    query=query, document_ids=document_ids, user_id=user_id, k=k
                )

            elif strategy == RAGStrategy.MMR:
                return await self.mmr_retriever.retrieve(
                    query=query, document_ids=document_ids, user_id=user_id, k=k
                )

            elif strategy == RAGStrategy.CONTEXTUAL_COMPRESSION:
                # 1. Retrieve candidates
                basic_res = await self.retrieve(
                    query=query,
                    strategy=RAGStrategy.BASIC,
                    document_ids=document_ids,
                    user_id=user_id,
                    k=k,
                )
                # 2. Compress sentences
                use_llm = kwargs.get("use_llm_compression", False)
                compressed_chunks = await self.compressor.compress_chunks(
                    chunks=basic_res.chunks, query=query, use_llm=use_llm
                )
                return AdvancedRAGResult(
                    query=query,
                    strategy_used=RAGStrategy.CONTEXTUAL_COMPRESSION,
                    chunks=compressed_chunks,
                    total_found=len(compressed_chunks),
                    applied_filters=basic_res.applied_filters,
                    metadata={"compressed": True},
                )

            elif strategy == RAGStrategy.RERANKING:
                candidate_k = kwargs.get("candidate_k", 12)
                use_llm = kwargs.get("use_llm_reranker", False)
                initial_res = await self.retrieve(
                    query=query,
                    strategy=RAGStrategy.BASIC,
                    document_ids=document_ids,
                    user_id=user_id,
                    k=candidate_k,
                )
                reranked_chunks = await self.reranker.rerank(
                    query=query,
                    chunks=initial_res.chunks,
                    top_k=k,
                    use_llm=use_llm,
                )
                return AdvancedRAGResult(
                    query=query,
                    strategy_used=RAGStrategy.RERANKING,
                    chunks=reranked_chunks,
                    total_found=len(reranked_chunks),
                    applied_filters=initial_res.applied_filters,
                    metadata={"initial_candidates": len(initial_res.chunks)},
                )

            elif strategy == RAGStrategy.PARENT_CHILD:
                return await self.parent_child_retriever.retrieve(
                    query=query, document_ids=document_ids, user_id=user_id, k=k
                )

            elif strategy == RAGStrategy.METADATA_FILTERING:
                filters = MetadataFilterBuilder.build_filter(
                    document_ids=document_ids,
                    user_id=user_id,
                    page_numbers=kwargs.get("page_numbers"),
                    min_page=kwargs.get("min_page"),
                    max_page=kwargs.get("max_page"),
                    extra_filters=kwargs.get("extra_filters"),
                )
                results = await self.vector_store.similarity_search_with_score(
                    query=query, k=k, filters=filters
                )
                chunks = [
                    RetrievedChunk(
                        chunk_id=str(doc.metadata.get("chunk_id", f"meta-{i}")),
                        content=doc.page_content,
                        document_id=str(doc.metadata.get("document_id", "unknown")),
                        filename=str(doc.metadata.get("filename", "unknown")),
                        page_number=int(doc.metadata.get("page_number", doc.metadata.get("page", 1))),
                        score=float(score),
                        metadata=doc.metadata,
                    )
                    for i, (doc, score) in enumerate(results)
                ]
                return AdvancedRAGResult(
                    query=query,
                    strategy_used=RAGStrategy.METADATA_FILTERING,
                    chunks=chunks,
                    total_found=len(chunks),
                    applied_filters=filters,
                )

            elif strategy == RAGStrategy.SELF_QUERY:
                return await self.self_query_retriever.retrieve(
                    query=query,
                    user_id=user_id,
                    base_document_ids=document_ids,
                    k=k,
                )

            elif strategy == RAGStrategy.CRAG:
                return await self.crag.retrieve_and_correct(
                    query=query,
                    document_ids=document_ids,
                    user_id=user_id,
                    k=k,
                    allow_web_fallback=kwargs.get("allow_web_fallback", True),
                    use_llm_grading=kwargs.get("use_llm_grading", False),
                )

            else:
                raise AdvancedRAGError(f"Unsupported RAG strategy: '{strategy}'")

        except Exception as e:
            logger.error(f"Error executing Advanced RAG strategy '{strategy}': {e}", exc_info=True)
            raise AdvancedRAGError(f"Advanced RAG execution failed: {e}")

    def format_context_with_citations(self, chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks with source citations."""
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

    async def answer_with_advanced_rag(
        self,
        query: str,
        strategy: Optional[RAGStrategy] = None,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        k: int = 4,
        conversation_history: Optional[List[Any]] = None,
        evaluate_result: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute end-to-end retrieval, grounded synthesis, and evaluation."""
        chosen_strategy = strategy or self.auto_select_strategy(query)
        logger.info(f"Executing answer_with_advanced_rag: strategy={chosen_strategy.value}")

        retrieval_result = await self.retrieve(
            query=query,
            strategy=chosen_strategy,
            document_ids=document_ids,
            user_id=user_id,
            k=k,
            conversation_history=conversation_history,
            **kwargs,
        )

        if not retrieval_result.chunks:
            return {
                "answer": "The uploaded documents do not contain sufficient information to answer this question.",
                "strategy": chosen_strategy.value,
                "sources": [],
                "chunks": [],
                "evaluation": RetrievalEvaluationMetrics(
                    context_relevance=0.0,
                    context_sufficiency=0.0,
                    citation_precision=1.0,
                    faithfulness_score=1.0,
                    overall_score=0.5,
                ).model_dump(),
                "fallback_applied": retrieval_result.fallback_applied,
            }

        context_str = self.format_context_with_citations(retrieval_result.chunks)
        prompt = (
            f"Retrieved Document Passages:\n\n{context_str}\n\n"
            f"Question: {query}\n\n"
            "Provide a grounded, cited answer using the instructions above."
        )

        llm = self._get_llm()
        messages = [
            SystemMessage(content=RAG_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]
        response = await llm.ainvoke(messages)
        raw_answer = response.content if hasattr(response, "content") else str(response)
        clean_answer = re.sub(r"<think>.*?</think>\s*", "", raw_answer, flags=re.DOTALL).strip()

        # Build unique sources list
        sources: List[Dict[str, Any]] = []
        seen = set()
        for chunk in retrieval_result.chunks:
            sig = (chunk.filename, chunk.page_number)
            if sig not in seen:
                seen.add(sig)
                sources.append({
                    "document_id": chunk.document_id,
                    "filename": chunk.filename,
                    "page_number": chunk.page_number,
                })

        # Evaluate if requested
        eval_metrics = None
        if evaluate_result:
            eval_metrics = await self.evaluator.evaluate(
                query=query,
                chunks=retrieval_result.chunks,
                answer=clean_answer,
                use_llm=False,
            )

        return {
            "answer": clean_answer,
            "strategy": chosen_strategy.value,
            "sources": sources,
            "chunks": [c.model_dump() for c in retrieval_result.chunks],
            "evaluation": eval_metrics.model_dump() if eval_metrics else None,
            "fallback_applied": retrieval_result.fallback_applied,
            "sufficiency_score": retrieval_result.sufficiency_score,
            "metadata": retrieval_result.metadata,
        }


_default_orchestrator: Optional[AdvancedRAGOrchestrator] = None


def get_advanced_rag_orchestrator() -> AdvancedRAGOrchestrator:
    """Dependency injection helper returning singleton AdvancedRAGOrchestrator."""
    global _default_orchestrator
    if _default_orchestrator is None:
        _default_orchestrator = AdvancedRAGOrchestrator()
    return _default_orchestrator

