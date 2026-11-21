"""Corrective RAG (CRAG) with document grading, query refinement, and web fallback."""

import json
import re
from typing import Any, Dict, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.rag.advanced.metadata_filter import MetadataFilterBuilder
from app.rag.advanced.query_rewriter import QueryRewriter
from app.rag.advanced.schemas import (
    AdvancedRAGResult,
    ChunkRelevanceScore,
    DocumentRelevanceGrade,
    RAGStrategy,
)
from app.rag.schemas import RetrievedChunk
from app.tools.web_search import WebSearchTool
from app.vector_store.chroma import ChromaVectorStore, get_vector_store

CRAG_GRADER_PROMPT = """You are a strict retrieval evaluator for an AI Research Assistant.
Evaluate whether the document chunk contains facts or information relevant to answering the user query.

Options:
- "relevant": The passage directly contains relevant facts or answers part of the question.
- "ambiguous": The passage is related to the topic but lacks direct facts or requires inference.
- "irrelevant": The passage does not help answer the question at all.

Output ONLY a JSON object:
{"grade": "relevant" | "ambiguous" | "irrelevant", "confidence": float, "reason": "short explanation"}
"""


class CorrectiveRAG:
    """Implements Corrective RAG: document grading, self-correcting query rewrite, and web search fallback."""

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        llm: Optional[Any] = None,
        query_rewriter: Optional[QueryRewriter] = None,
        web_search_tool: Optional[WebSearchTool] = None,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.llm = llm
        self.query_rewriter = query_rewriter or QueryRewriter(llm=llm)
        self.web_search_tool = web_search_tool or WebSearchTool()

    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        return get_llm_factory().create_resilient_llm()

    def grade_chunk_heuristic(self, query: str, content: str) -> ChunkRelevanceScore:
        """Deterministic term-overlap relevance grader."""
        q_terms = set(re.findall(r"\w+", query.lower()))
        stopwords = {"the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "for", "of", "to", "and", "or"}
        q_terms = {t for t in q_terms if t not in stopwords and len(t) > 2}

        if not q_terms:
            return ChunkRelevanceScore(
                chunk_id="heuristic",
                score=0.5,
                grade=DocumentRelevanceGrade.AMBIGUOUS,
                rationale="Query contains only common stop words",
            )

        c_terms = set(re.findall(r"\w+", content.lower()))
        overlap = len(q_terms.intersection(c_terms)) / len(q_terms)

        if overlap >= 0.4:
            grade = DocumentRelevanceGrade.RELEVANT
            score = round(min(1.0, 0.6 + overlap * 0.4), 3)
        elif overlap >= 0.15:
            grade = DocumentRelevanceGrade.AMBIGUOUS
            score = round(0.3 + overlap * 0.5, 3)
        else:
            grade = DocumentRelevanceGrade.IRRELEVANT
            score = round(overlap * 0.5, 3)

        return ChunkRelevanceScore(
            chunk_id="heuristic",
            score=score,
            grade=grade,
            rationale=f"Term overlap ratio: {round(overlap, 2)}",
        )

    async def grade_chunk(
        self, query: str, chunk: RetrievedChunk, use_llm: bool = False
    ) -> ChunkRelevanceScore:
        """Grade a single retrieved chunk's relevance to the query."""
        if not use_llm:
            res = self.grade_chunk_heuristic(query, chunk.content)
            res.chunk_id = chunk.chunk_id
            return res

        try:
            llm = self._get_llm()
            prompt = f"Query: {query}\n\nPassage:\n{chunk.content[:500]}"
            messages = [
                SystemMessage(content=CRAG_GRADER_PROMPT),
                HumanMessage(content=prompt),
            ]
            response = await llm.ainvoke(messages)
            raw = response.content if hasattr(response, "content") else str(response)
            cleaned = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL).strip()

            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                data = json.loads(match.group(0))
                grade_str = str(data.get("grade", "relevant")).lower()
                grade = (
                    DocumentRelevanceGrade(grade_str)
                    if grade_str in ["relevant", "ambiguous", "irrelevant"]
                    else DocumentRelevanceGrade.AMBIGUOUS
                )
                conf = float(data.get("confidence", 0.7))
                return ChunkRelevanceScore(
                    chunk_id=chunk.chunk_id,
                    score=conf,
                    grade=grade,
                    rationale=str(data.get("reason", "")),
                )
        except Exception as e:
            logger.warning(f"LLM grading failed, falling back to heuristic: {e}")

        res = self.grade_chunk_heuristic(query, chunk.content)
        res.chunk_id = chunk.chunk_id
        return res

    async def grade_chunks(
        self, query: str, chunks: List[RetrievedChunk], use_llm: bool = False
    ) -> tuple[List[ChunkRelevanceScore], float]:
        """Grade all chunks and compute context sufficiency score."""
        if not chunks:
            return [], 0.0

        scores: List[ChunkRelevanceScore] = []
        for c in chunks:
            sc = await self.grade_chunk(query, c, use_llm=use_llm)
            scores.append(sc)

        rel_count = sum(1 for s in scores if s.grade == DocumentRelevanceGrade.RELEVANT)
        amb_count = sum(1 for s in scores if s.grade == DocumentRelevanceGrade.AMBIGUOUS)

        # Sufficiency: proportion of useful evidence
        total = len(chunks)
        sufficiency = (rel_count * 1.0 + amb_count * 0.5) / max(1, total)
        return scores, round(sufficiency, 3)

    async def retrieve_and_correct(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        k: int = 4,
        allow_web_fallback: bool = True,
        use_llm_grading: bool = False,
    ) -> AdvancedRAGResult:
        """Execute full CRAG pipeline with grading, self-correction, and fallback."""
        filters = MetadataFilterBuilder.build_filter(document_ids=document_ids, user_id=user_id)

        # 1. Initial retrieval
        initial_results = await self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filters=filters,
        )

        initial_chunks: List[RetrievedChunk] = []
        for i, (doc, score) in enumerate(initial_results):
            meta = doc.metadata or {}
            initial_chunks.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", f"crag-{i}")),
                    content=doc.page_content,
                    document_id=str(meta.get("document_id", "unknown")),
                    filename=str(meta.get("filename", "unknown")),
                    page_number=int(meta.get("page_number", meta.get("page", 1))),
                    score=float(score),
                    metadata=meta,
                )
            )

        # 2. Grade chunks
        scores, sufficiency = await self.grade_chunks(
            query=query, chunks=initial_chunks, use_llm=use_llm_grading
        )

        logger.info(
            f"CRAG Evaluation for '{query[:50]}': sufficiency={sufficiency}, initial_chunks={len(initial_chunks)}"
        )

        # Case 1: High quality / Relevant
        if sufficiency >= 0.6 and initial_chunks:
            # Filter out strictly irrelevant chunks if we have sufficient relevant ones
            filtered_chunks = [
                c for c, sc in zip(initial_chunks, scores)
                if sc.grade != DocumentRelevanceGrade.IRRELEVANT
            ] or initial_chunks
            return AdvancedRAGResult(
                query=query,
                strategy_used=RAGStrategy.CRAG,
                chunks=filtered_chunks,
                total_found=len(filtered_chunks),
                applied_filters=filters,
                sufficiency_score=sufficiency,
                fallback_applied=False,
                metadata={"action": "pass_through", "grades": [s.model_dump() for s in scores]},
            )

        # Case 2: Ambiguous (0.3 <= sufficiency < 0.6) -> Rewrite query and re-retrieve
        rewritten_queries: List[str] = []
        if 0.3 <= sufficiency < 0.6 and initial_chunks:
            rewritten = await self.query_rewriter.rewrite_query(query)
            rewritten_queries.append(rewritten)
            logger.info(f"CRAG Ambiguous: rewrote query to '{rewritten}'")

            second_results = await self.vector_store.similarity_search_with_score(
                query=rewritten,
                k=k,
                filters=filters,
            )

            second_chunks: List[RetrievedChunk] = []
            for i, (doc, score) in enumerate(second_results):
                meta = doc.metadata or {}
                second_chunks.append(
                    RetrievedChunk(
                        chunk_id=str(meta.get("chunk_id", f"crag-second-{i}")),
                        content=doc.page_content,
                        document_id=str(meta.get("document_id", "unknown")),
                        filename=str(meta.get("filename", "unknown")),
                        page_number=int(meta.get("page_number", meta.get("page", 1))),
                        score=float(score),
                        metadata=meta,
                    )
                )

            # Combine and deduplicate
            seen = set()
            combined: List[RetrievedChunk] = []
            for c in second_chunks + initial_chunks:
                sig = (c.document_id, c.page_number, c.content[:60])
                if sig not in seen:
                    seen.add(sig)
                    combined.append(c)

            new_scores, new_sufficiency = await self.grade_chunks(
                query=query, chunks=combined[:k], use_llm=use_llm_grading
            )

            if new_sufficiency >= 0.4:
                return AdvancedRAGResult(
                    query=query,
                    strategy_used=RAGStrategy.CRAG,
                    chunks=combined[:k],
                    total_found=len(combined[:k]),
                    rewritten_queries=rewritten_queries,
                    applied_filters=filters,
                    sufficiency_score=new_sufficiency,
                    fallback_applied=False,
                    metadata={"action": "query_rewritten", "grades": [s.model_dump() for s in new_scores]},
                )

        # Case 3: Poor quality / Irrelevant (< 0.3) -> Web search fallback if permitted
        if allow_web_fallback:
            logger.info(f"CRAG Insufficient ({sufficiency}): executing Web Search fallback for '{query}'")
            try:
                web_result = await self.web_search_tool._arun(query=query, max_results=3)
                web_chunk = RetrievedChunk(
                    chunk_id="web-fallback-0",
                    content=str(web_result),
                    document_id="web-search-engine",
                    filename="duckduckgo_web_search",
                    page_number=1,
                    score=0.85,
                    metadata={"is_web_fallback": True, "source_url": "web"},
                )
                return AdvancedRAGResult(
                    query=query,
                    strategy_used=RAGStrategy.CRAG,
                    chunks=[web_chunk],
                    total_found=1,
                    rewritten_queries=rewritten_queries or None,
                    applied_filters=filters,
                    sufficiency_score=0.2,
                    fallback_applied=True,
                    metadata={"action": "web_search_fallback", "initial_sufficiency": sufficiency},
                )
            except Exception as e:
                logger.error(f"CRAG Web fallback failed: {e}")

        # Final fallback: return whatever was retrieved with sufficiency score
        return AdvancedRAGResult(
            query=query,
            strategy_used=RAGStrategy.CRAG,
            chunks=initial_chunks,
            total_found=len(initial_chunks),
            rewritten_queries=rewritten_queries or None,
            applied_filters=filters,
            sufficiency_score=sufficiency,
            fallback_applied=False,
            metadata={"action": "insufficient_documents_flagged", "grades": [s.model_dump() for s in scores]},
        )
