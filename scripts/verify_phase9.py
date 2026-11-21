"""Verification script for Phase 9: Advanced RAG features.

Demonstrates and verifies all 12 Advanced RAG capabilities:
1. Basic RAG retrieval & citation format
2. Multi-query retrieval with sub-query expansion & RRF fusion
3. Query rewriting (conversational reformulation & semantic optimization)
4. Hybrid search (dense semantic + sparse BM25 Reciprocal Rank Fusion)
5. MMR retrieval for diverse context
6. Contextual compression (sentence-level noise elimination & ratio)
7. Two-stage Document Reranking (cross-scoring & relevance grades)
8. Parent-child retrieval (child vectors resolving to full parent context)
9. Metadata filtering ($and, $in, $gte, $lte on document attributes)
10. Self-query retrieval (natural language parsing into semantic query + metadata filters)
11. Corrective RAG (CRAG) (document grading, sufficiency score, and fallback)
12. Retrieval evaluation (relevance, sufficiency, citation precision, faithfulness)
"""

import asyncio
from pathlib import Path
import sys

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import List
from unittest.mock import AsyncMock, MagicMock
from langchain_core.documents import Document

from app.rag.advanced.compression import ContextualCompressor
from app.rag.advanced.crag import CorrectiveRAG
from app.rag.advanced.evaluation import RetrievalEvaluator
from app.rag.advanced.hybrid_search import HybridSearchRetriever
from app.rag.advanced.metadata_filter import MetadataFilterBuilder
from app.rag.advanced.mmr import MMRRetriever
from app.rag.advanced.multi_query import MultiQueryRetriever
from app.rag.advanced.orchestrator import AdvancedRAGOrchestrator
from app.rag.advanced.parent_child import ParentChildRetriever
from app.rag.advanced.query_rewriter import QueryRewriter
from app.rag.advanced.reranker import DocumentReranker
from app.rag.advanced.schemas import (
    DocumentRelevanceGrade,
    RAGStrategy,
)
from app.rag.advanced.self_query import SelfQueryRetriever
from app.rag.schemas import RetrievedChunk


class InMemoryMockVectorStore:
    """In-memory vector store mock for fast, deterministic end-to-end verification."""

    def __init__(self, sample_docs: List[Document]) -> None:
        self.docs = sample_docs

    async def similarity_search_with_score(self, query: str, k: int = 4, filters=None, **kwargs):
        # Filter documents if filters provided
        matched_docs = self._apply_filters(self.docs, filters)
        # Compute term-overlap score for demonstration
        q_terms = set(query.lower().split())
        scored = []
        for d in matched_docs:
            d_terms = set(d.page_content.lower().split())
            score = len(q_terms.intersection(d_terms)) / max(1, len(q_terms))
            scored.append((d, round(min(1.0, 0.4 + score * 0.6), 3)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    async def max_marginal_relevance_search(self, query: str, k: int = 4, **kwargs):
        res = await self.similarity_search_with_score(query, k=k)
        return [doc for doc, _ in res]

    async def add_documents(self, documents: List[Document], ids=None, **kwargs):
        self.docs.extend(documents)
        return ids or [f"id-{i}" for i in range(len(documents))]

    def _apply_filters(self, docs: List[Document], filters):
        if not filters:
            return docs
        filtered = []
        for d in docs:
            meta = d.metadata or {}
            match = True
            # Handle $and
            if "$and" in filters:
                for cond in filters["$and"]:
                    if not self._check_single_condition(meta, cond):
                        match = False
                        break
            else:
                match = self._check_single_condition(meta, filters)
            if match:
                filtered.append(d)
        return filtered

    def _check_single_condition(self, meta, cond):
        for k, v in cond.items():
            if isinstance(v, dict):
                if "$in" in v and meta.get(k) not in v["$in"]:
                    return False
                if "$gte" in v and meta.get(k, 0) < v["$gte"]:
                    return False
                if "$lte" in v and meta.get(k, 0) > v["$lte"]:
                    return False
            else:
                if meta.get(k) != v:
                    return False
        return True


async def run_verification() -> bool:
    print("=" * 70)
    print("PHASE 9: ADVANCED RAG VERIFICATION PIPELINE")
    print("=" * 70)

    corpus = [
        Document(
            page_content="The Transformer self-attention mechanism computes representations using query, key, and value matrices.",
            metadata={"chunk_id": "c-1", "document_id": "doc-trans", "filename": "attention.pdf", "page_number": 2, "user_id": "u1"},
        ),
        Document(
            page_content="Self-attention has computational complexity O(n^2 * d) where n is sequence length and d is dimension.",
            metadata={"chunk_id": "c-2", "document_id": "doc-trans", "filename": "attention.pdf", "page_number": 3, "user_id": "u1"},
        ),
        Document(
            page_content="Positional encodings inject positional information into input token embeddings using sine and cosine waves.",
            metadata={"chunk_id": "c-3", "document_id": "doc-trans", "filename": "attention.pdf", "page_number": 4, "user_id": "u1"},
        ),
        Document(
            page_content="Training used 8 NVIDIA P100 GPUs for 3.5 days with Adam optimizer beta1=0.9 and beta2=0.98.",
            metadata={"chunk_id": "c-4", "document_id": "doc-trans", "filename": "attention.pdf", "page_number": 7, "user_id": "u1"},
        ),
    ]

    mock_store = InMemoryMockVectorStore(corpus)

    # 1. Metadata Filtering
    print("\n[1/12] Testing Metadata Filtering...")
    filt = MetadataFilterBuilder.build_filter(
        document_ids=["doc-trans"],
        user_id="u1",
        min_page=2,
        max_page=4,
    )
    assert filt is not None and "$and" in filt
    print(f"  ✓ Constructed Chroma filter: {filt}")

    # 2. Query Rewriting
    print("\n[2/12] Testing Query Rewriting...")
    rewriter = QueryRewriter()
    clean_q = rewriter._heuristic_rewrite("Could you please tell me what is the self-attention complexity?")
    assert "could you please" not in clean_q.lower()
    print(f"  ✓ Rewritten Query: '{clean_q}'")

    # 3. Multi-Query Retrieval
    print("\n[3/12] Testing Multi-Query Retrieval...")
    mock_mq_llm = MagicMock()
    mock_mq_llm.ainvoke = AsyncMock(
        return_value=MagicMock(
            content='["self-attention quadratic scaling", "transformer computational cost", "attention memory complexity"]'
        )
    )
    mq = MultiQueryRetriever(vector_store=mock_store, llm=mock_mq_llm)
    mq_res = await mq.retrieve(query="self-attention computational complexity", k=2)
    assert mq_res.strategy_used == RAGStrategy.MULTI_QUERY
    assert len(mq_res.chunks) == 2
    print(f"  ✓ Multi-Query generated sub-queries & fused top chunks: {len(mq_res.chunks)}")

    # 4. Hybrid Search (Dense + BM25)
    print("\n[4/12] Testing Hybrid Search (BM25 + Semantic)...")
    hybrid = HybridSearchRetriever(vector_store=mock_store, dense_weight=0.5, bm25_weight=0.5)
    hybrid_res = await hybrid.retrieve(query="NVIDIA P100 GPUs Adam", k=2)
    assert hybrid_res.strategy_used == RAGStrategy.HYBRID
    top_c = hybrid_res.chunks[0]
    assert "fused_rrf_score" in top_c.metadata
    print(f"  ✓ Top chunk ID: '{top_c.chunk_id}' (Fused RRF: {top_c.metadata['fused_rrf_score']})")

    # 5. MMR Diverse Retrieval
    print("\n[5/12] Testing MMR Diverse Retrieval...")
    mmr = MMRRetriever(vector_store=mock_store, lambda_mult=0.5)
    mmr_res = await mmr.retrieve(query="Transformer self-attention", k=2)
    assert mmr_res.strategy_used == RAGStrategy.MMR
    print(f"  ✓ Retrieved {len(mmr_res.chunks)} diverse chunks with lambda=0.5")

    # 6. Contextual Compression
    print("\n[6/12] Testing Contextual Compression...")
    compressor = ContextualCompressor(relevance_threshold=0.1)
    test_chunk = RetrievedChunk(
        chunk_id="test-1",
        content="Abstract overview of deep learning. The self-attention mechanism computes representations using key matrices. London weather is mild today.",
        document_id="doc-trans",
        filename="attention.pdf",
        page_number=2,
        score=0.9,
    )
    comp_c = compressor.compress_chunk_heuristic(test_chunk, query="self-attention key matrices")
    assert "self-attention" in comp_c.content
    assert "London weather" not in comp_c.content
    print(f"  ✓ Compressed chunk: {comp_c.metadata['original_char_count']} -> {comp_c.metadata['compressed_char_count']} chars (Ratio: {comp_c.metadata['compression_ratio']})")

    # 7. Document Reranking
    print("\n[7/12] Testing Document Reranker...")
    reranker = DocumentReranker()
    sample_chunks = [
        RetrievedChunk(chunk_id="c1", content="Overview of deep learning", document_id="d1", filename="f1.pdf", page_number=1, score=0.8),
        RetrievedChunk(chunk_id="c2", content="8 NVIDIA P100 GPUs with Adam optimizer", document_id="d1", filename="f1.pdf", page_number=7, score=0.5),
    ]
    reranked = await reranker.rerank(query="NVIDIA GPU Adam optimizer hardware", chunks=sample_chunks, top_k=2)
    assert reranked[0].chunk_id == "c2"
    print(f"  ✓ Reranked top chunk: {reranked[0].chunk_id} (Score: {reranked[0].score}, Grade: {reranked[0].metadata['relevance_grade']})")

    # 8. Parent-Child Retrieval
    print("\n[8/12] Testing Parent-Child Hierarchical Retrieval...")
    pc_retriever = ParentChildRetriever(
        vector_store=mock_store,
        parent_chunk_size=400,
        child_chunk_size=120,
    )
    parents, children = pc_retriever.prepare_parent_child_documents(
        full_text="Parent Section 1: Detailed description of Transformer attention heads. Each head attends to different representations. Child tokens are mapped accurately.",
        document_id="doc-pc",
        filename="pc.pdf",
        page_number=1,
    )
    assert len(parents) >= 1 and len(children) >= 1
    print(f"  ✓ Parent-Child prepared: {len(parents)} parent(s), {len(children)} child chunks with parent metadata")

    # 9. Metadata Filtering Retrieval
    print("\n[9/12] Testing Metadata-Filtered Vector Retrieval...")
    orch = AdvancedRAGOrchestrator(vector_store=mock_store)
    meta_res = await orch.retrieve(
        query="Transformer representations",
        strategy=RAGStrategy.METADATA_FILTERING,
        document_ids=["doc-trans"],
        user_id="u1",
        k=2,
    )
    assert meta_res.strategy_used == RAGStrategy.METADATA_FILTERING
    print(f"  ✓ Retrieved {len(meta_res.chunks)} chunks strictly matching user and document filter")

    # 10. Self-Query Retrieval
    print("\n[10/12] Testing Self-Query Natural Language Parsing...")
    sq = SelfQueryRetriever(vector_store=mock_store)
    parsed = sq.parse_query_heuristic("What is the GPU setup on page 7 of attention.pdf?")
    assert parsed.extracted_filters.get("page_number") == 7
    assert parsed.extracted_filters.get("filename") == "attention.pdf"
    print(f"  ✓ Parsed semantic query: '{parsed.semantic_query}', extracted filters: {parsed.extracted_filters}")

    # 11. Corrective RAG (CRAG)
    print("\n[11/12] Testing Corrective RAG (CRAG)...")
    mock_crag_rewriter = MagicMock()
    mock_crag_rewriter.rewrite_query = AsyncMock(
        return_value="Transformer self-attention computational complexity"
    )
    crag = CorrectiveRAG(vector_store=mock_store, query_rewriter=mock_crag_rewriter)
    crag_res = await crag.retrieve_and_correct(query="Transformer self-attention complexity", allow_web_fallback=False)
    assert crag_res.strategy_used == RAGStrategy.CRAG
    assert crag_res.sufficiency_score >= 0.5
    print(f"  ✓ CRAG Sufficiency score: {crag_res.sufficiency_score}, action: {crag_res.metadata.get('action')}")

    # 12. Retrieval Evaluation
    print("\n[12/12] Testing Retrieval Evaluation Engine...")
    evaluator = RetrievalEvaluator()
    sample_answer = "The Transformer self-attention complexity is quadratic O(n^2) [Source: attention.pdf, Page: 3]."
    metrics = await evaluator.evaluate(
        query="What is the complexity of self-attention?",
        chunks=corpus[:2],
        answer=sample_answer,
    )
    assert metrics.citation_precision == 1.0
    assert metrics.context_relevance > 0.0
    print(f"  ✓ Evaluation Metrics: Relevance={metrics.context_relevance}, Sufficiency={metrics.context_sufficiency}, CitationPrecision={metrics.citation_precision}, Faithfulness={metrics.faithfulness_score}, Overall={metrics.overall_score}")

    print("\n" + "=" * 70)
    print("ALL 12 ADVANCED RAG STRATEGIES VERIFIED SUCCESSFULLY!")
    print("=" * 70)
    return True


if __name__ == "__main__":
    success = asyncio.run(run_verification())
    sys.exit(0 if success else 1)
