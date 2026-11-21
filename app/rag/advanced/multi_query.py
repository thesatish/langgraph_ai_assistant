"""Multi-Query Retrieval with Sub-Query Expansion and Reciprocal Rank Fusion (RRF)."""

import json
import re
from typing import Any, Dict, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage

from app.core.logging import logger
from app.llm.factory import get_llm_factory
from app.rag.advanced.metadata_filter import MetadataFilterBuilder
from app.rag.advanced.schemas import AdvancedRAGResult, RAGStrategy
from app.rag.schemas import RetrievedChunk
from app.vector_store.chroma import ChromaVectorStore, get_vector_store

MULTI_QUERY_PROMPT = """You are an AI research retrieval expert.
Your goal is to generate 3 diverse search query variations of the user's input question.
Each variation should look at the question from a different angle, using alternative terminology, synonyms, or technical keywords to maximize document retrieval recall.

Rules:
1. Generate exactly 3 alternative queries.
2. Output ONLY a valid JSON list of strings, for example:
["query variation 1", "query variation 2", "query variation 3"]
3. Do not include markdown formatting or commentary.
"""


class MultiQueryRetriever:
    """Expands queries into multiple viewpoints and aggregates results with Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        llm: Optional[Any] = None,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.llm = llm
        self.rrf_k = rrf_k

    def _get_llm(self) -> Any:
        if self.llm is not None:
            return self.llm
        return get_llm_factory().create_resilient_llm()

    async def generate_queries(self, query: str) -> List[str]:
        """Generate alternative query formulations."""
        queries = [query.strip()]
        try:
            llm = self._get_llm()
            messages = [
                SystemMessage(content=MULTI_QUERY_PROMPT),
                HumanMessage(content=f"Original Question: {query}"),
            ]
            response = await llm.ainvoke(messages)
            raw = response.content if hasattr(response, "content") else str(response)
            cleaned = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL).strip()

            # Extract JSON list
            match = re.search(r"\[.*\]", cleaned, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    for item in parsed:
                        s = str(item).strip()
                        if s and s not in queries:
                            queries.append(s)
        except Exception as e:
            logger.warning(f"Multi-query expansion LLM call failed: {e}. Falling back to default variations.")
            # Fallback simple keyword variations
            terms = query.strip().split()
            if len(terms) > 3:
                queries.append(" ".join(terms[:len(terms)//2]))
                queries.append(" ".join(terms[len(terms)//2:]))

        logger.info(f"MultiQuery expanded '{query}' into {len(queries)} variations: {queries}")
        return queries

    async def retrieve(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        k: int = 4,
        candidate_k: int = 8,
    ) -> AdvancedRAGResult:
        """Execute multi-query retrieval with Reciprocal Rank Fusion."""
        sub_queries = await self.generate_queries(query)
        filters = MetadataFilterBuilder.build_filter(document_ids=document_ids, user_id=user_id)

        # Dictionary mapping chunk_id -> (RetrievedChunk, rrf_score)
        chunk_map: Dict[str, RetrievedChunk] = {}
        rrf_scores: Dict[str, float] = {}

        for q in sub_queries:
            results = await self.vector_store.similarity_search_with_score(
                query=q,
                k=candidate_k,
                filters=filters,
            )
            for rank_idx, (doc, _) in enumerate(results, start=1):
                meta = doc.metadata or {}
                chunk_id = meta.get("chunk_id", f"doc-{meta.get('document_id')}-p{meta.get('page_number')}-{rank_idx}")

                if chunk_id not in chunk_map:
                    chunk_map[chunk_id] = RetrievedChunk(
                        chunk_id=chunk_id,
                        content=doc.page_content,
                        document_id=str(meta.get("document_id", "unknown")),
                        filename=str(meta.get("filename", "unknown")),
                        page_number=int(meta.get("page_number", meta.get("page", 1))),
                        score=0.0,
                        metadata=meta,
                    )
                    rrf_scores[chunk_id] = 0.0

                # Reciprocal Rank Fusion: 1 / (rrf_k + rank)
                rrf_scores[chunk_id] += 1.0 / (self.rrf_k + rank_idx)

        # Sort chunks by RRF score descending
        sorted_chunk_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)
        top_chunks: List[RetrievedChunk] = []

        max_score = max(rrf_scores.values()) if rrf_scores else 1.0
        for cid in sorted_chunk_ids[:k]:
            chunk = chunk_map[cid]
            # Normalize RRF score to 0..1 range
            normalized_score = min(1.0, rrf_scores[cid] / max_score) if max_score > 0 else 1.0
            chunk.score = round(normalized_score, 4)
            top_chunks.append(chunk)

        logger.info(
            f"MultiQueryRetriever: pooled {len(chunk_map)} unique chunks across {len(sub_queries)} queries, returning top {len(top_chunks)}"
        )
        return AdvancedRAGResult(
            query=query,
            strategy_used=RAGStrategy.MULTI_QUERY,
            chunks=top_chunks,
            total_found=len(top_chunks),
            rewritten_queries=sub_queries,
            applied_filters=filters,
            metadata={"total_unique_pooled": len(chunk_map), "rrf_k": self.rrf_k},
        )

