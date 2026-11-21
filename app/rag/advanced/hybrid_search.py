"""Hybrid Search combining Dense Vector Retrieval with Sparse BM25 Keyword Search."""

import re
from typing import Any, Dict, List, Optional
from rank_bm25 import BM25Okapi

from app.core.logging import logger
from app.rag.advanced.metadata_filter import MetadataFilterBuilder
from app.rag.advanced.schemas import AdvancedRAGResult, RAGStrategy
from app.rag.schemas import RetrievedChunk
from app.vector_store.chroma import ChromaVectorStore, get_vector_store


class HybridSearchRetriever:
    """Combines dense semantic vector search with sparse BM25 keyword matching via RRF."""

    def __init__(
        self,
        vector_store: Optional[ChromaVectorStore] = None,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = 60,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple tokenizer for BM25: lowercase alphanumeric tokens."""
        return re.findall(r"\w+", text.lower())

    async def retrieve(
        self,
        query: str,
        document_ids: Optional[List[str]] = None,
        user_id: Optional[str] = None,
        k: int = 4,
        candidate_pool_size: int = 30,
    ) -> AdvancedRAGResult:
        """Execute hybrid search balancing semantic and exact-keyword relevance."""
        filters = MetadataFilterBuilder.build_filter(document_ids=document_ids, user_id=user_id)

        # 1. Fetch dense candidates
        dense_results = await self.vector_store.similarity_search_with_score(
            query=query,
            k=candidate_pool_size,
            filters=filters,
        )

        if not dense_results:
            return AdvancedRAGResult(
                query=query,
                strategy_used=RAGStrategy.HYBRID,
                chunks=[],
                total_found=0,
                applied_filters=filters,
            )

        # 2. Build candidate chunk list
        candidates: List[RetrievedChunk] = []
        tokenized_corpus: List[List[str]] = []

        for i, (doc, score) in enumerate(dense_results):
            meta = doc.metadata or {}
            chunk_id = meta.get("chunk_id", f"hybrid-cand-{i}")
            content = doc.page_content

            chunk = RetrievedChunk(
                chunk_id=chunk_id,
                content=content,
                document_id=str(meta.get("document_id", "unknown")),
                filename=str(meta.get("filename", "unknown")),
                page_number=int(meta.get("page_number", meta.get("page", 1))),
                score=float(score),
                metadata=meta,
            )
            candidates.append(chunk)
            tokenized_corpus.append(self._tokenize(content))

        # 3. Dense ranking: rank 1 is best
        dense_ranks: Dict[str, int] = {
            c.chunk_id: rank for rank, c in enumerate(candidates, start=1)
        }

        # 4. Sparse BM25 ranking
        query_tokens = self._tokenize(query)
        bm25_ranks: Dict[str, int] = {}

        if query_tokens and tokenized_corpus:
            bm25 = BM25Okapi(tokenized_corpus)
            bm25_scores = bm25.get_scores(query_tokens)

            # Sort indices by BM25 score descending
            sorted_bm25_indices = sorted(
                range(len(bm25_scores)), key=lambda idx: bm25_scores[idx], reverse=True
            )
            for rank, idx in enumerate(sorted_bm25_indices, start=1):
                bm25_ranks[candidates[idx].chunk_id] = rank
        else:
            # Fallback if no query tokens
            for rank, c in enumerate(candidates, start=1):
                bm25_ranks[c.chunk_id] = rank

        # 5. Weighted Reciprocal Rank Fusion (RRF)
        fused_scores: Dict[str, float] = {}
        for c in candidates:
            cid = c.chunk_id
            d_rank = dense_ranks.get(cid, candidate_pool_size)
            b_rank = bm25_ranks.get(cid, candidate_pool_size)

            dense_rrf = 1.0 / (self.rrf_k + d_rank)
            bm25_rrf = 1.0 / (self.rrf_k + b_rank)

            score = (self.dense_weight * dense_rrf) + (self.bm25_weight * bm25_rrf)
            fused_scores[cid] = score

        # 6. Sort by fused score descending
        sorted_candidates = sorted(
            candidates, key=lambda c: fused_scores[c.chunk_id], reverse=True
        )

        max_score = max(fused_scores.values()) if fused_scores else 1.0
        final_chunks: List[RetrievedChunk] = []

        for c in sorted_candidates[:k]:
            cid = c.chunk_id
            norm_score = min(1.0, fused_scores[cid] / max_score) if max_score > 0 else 1.0
            c.score = round(norm_score, 4)
            c.metadata["dense_rank"] = dense_ranks.get(cid)
            c.metadata["bm25_rank"] = bm25_ranks.get(cid)
            c.metadata["fused_rrf_score"] = round(fused_scores[cid], 5)
            final_chunks.append(c)

        logger.info(
            f"HybridSearchRetriever: evaluated {len(candidates)} candidates, returning top {len(final_chunks)}"
        )
        return AdvancedRAGResult(
            query=query,
            strategy_used=RAGStrategy.HYBRID,
            chunks=final_chunks,
            total_found=len(final_chunks),
            applied_filters=filters,
            metadata={
                "dense_weight": self.dense_weight,
                "bm25_weight": self.bm25_weight,
                "pool_size": len(candidates),
            },
        )

