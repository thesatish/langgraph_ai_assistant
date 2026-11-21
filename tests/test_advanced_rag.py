"""Unit tests for Phase 9: Advanced RAG features.

Tests all 12 Advanced RAG techniques independently:
1. Basic RAG
2. Multi-query retrieval
3. Query rewriting
4. Hybrid search (Dense + BM25)
5. MMR search
6. Contextual compression
7. Reranking
8. Parent-child retrieval
9. Metadata filtering
10. Self-query retrieval
11. Corrective RAG (CRAG)
12. Retrieval evaluation
"""

from unittest.mock import AsyncMock, MagicMock, patch
import pytest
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


@pytest.fixture
def sample_retrieved_chunks():
    """Sample chunks for testing rerankers, compressors, and evaluators."""
    return [
        RetrievedChunk(
            chunk_id="chunk-1",
            content="The Transformer architecture relies entirely on self-attention mechanisms to compute representations.",
            document_id="doc-100",
            filename="attention_paper.pdf",
            page_number=2,
            score=0.92,
            metadata={"document_id": "doc-100", "filename": "attention_paper.pdf", "page_number": 2},
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            content="Multi-head attention allows the model to jointly attend to information from different representation subspaces.",
            document_id="doc-100",
            filename="attention_paper.pdf",
            page_number=4,
            score=0.85,
            metadata={"document_id": "doc-100", "filename": "attention_paper.pdf", "page_number": 4},
        ),
        RetrievedChunk(
            chunk_id="chunk-3",
            content="Training was conducted on 8 NVIDIA P100 GPUs for 3.5 days using Adam optimizer with beta1=0.9.",
            document_id="doc-100",
            filename="attention_paper.pdf",
            page_number=7,
            score=0.60,
            metadata={"document_id": "doc-100", "filename": "attention_paper.pdf", "page_number": 7},
        ),
    ]


@pytest.fixture
def mock_vector_store():
    """Mock ChromaVectorStore for fast deterministic tests."""
    mock_store = MagicMock()
    mock_store.similarity_search_with_score = AsyncMock(
        return_value=[
            (
                Document(
                    page_content="The Transformer self-attention complexity is quadratic O(n^2) with sequence length.",
                    metadata={"chunk_id": "doc-100-p3-1", "document_id": "doc-100", "filename": "attention.pdf", "page_number": 3},
                ),
                0.91,
            ),
            (
                Document(
                    page_content="Positional encodings are added to input embeddings to inject sequence order.",
                    metadata={"chunk_id": "doc-100-p4-1", "document_id": "doc-100", "filename": "attention.pdf", "page_number": 4},
                ),
                0.78,
            ),
        ]
    )
    mock_store.max_marginal_relevance_search = AsyncMock(
        return_value=[
            Document(
                page_content="MMR search result passage 1 discussing attention mechanisms.",
                metadata={"chunk_id": "mmr-1", "document_id": "doc-100", "filename": "attention.pdf", "page_number": 1},
            ),
            Document(
                page_content="MMR search result passage 2 discussing feed-forward networks.",
                metadata={"chunk_id": "mmr-2", "document_id": "doc-100", "filename": "attention.pdf", "page_number": 5},
            ),
        ]
    )
    mock_store.add_documents = AsyncMock(return_value=["id-1", "id-2", "id-3"])
    return mock_store


# =====================================================================
# 1. Metadata Filtering Tests
# =====================================================================

def test_metadata_filter_single_doc():
    filt = MetadataFilterBuilder.build_filter(document_ids="doc-1")
    assert filt == {"document_id": "doc-1"}


def test_metadata_filter_multi_conditions():
    filt = MetadataFilterBuilder.build_filter(
        document_ids=["doc-1", "doc-2"],
        user_id="user-42",
        page_numbers=[3, 4],
    )
    assert "$and" in filt
    assert len(filt["$and"]) == 3
    assert {"document_id": {"$in": ["doc-1", "doc-2"]}} in filt["$and"]
    assert {"user_id": "user-42"} in filt["$and"]
    assert {"page_number": {"$in": [3, 4]}} in filt["$and"]


def test_metadata_filter_page_range():
    filt = MetadataFilterBuilder.build_filter(min_page=2, max_page=6)
    assert "$and" in filt
    assert {"page_number": {"$gte": 2}} in filt["$and"]
    assert {"page_number": {"$lte": 6}} in filt["$and"]


# =====================================================================
# 2. Query Rewriting Tests
# =====================================================================

@pytest.mark.asyncio
async def test_query_rewriter_heuristic_cleaning():
    rewriter = QueryRewriter()
    clean = rewriter._heuristic_rewrite("Could you please tell me what is the self-attention mechanism?")
    assert "could you please" not in clean.lower()
    assert "self-attention mechanism" in clean.lower()


@pytest.mark.asyncio
async def test_query_rewriter_llm_guided():
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(
        return_value=MagicMock(content="Transformer self-attention computational complexity")
    )
    rewriter = QueryRewriter(llm=mock_llm)
    res = await rewriter.rewrite_query(
        query="What is its complexity?",
        conversation_history=["User: Tell me about the Transformer model."],
    )
    assert res == "Transformer self-attention computational complexity"


# =====================================================================
# 3. Multi-Query Retrieval Tests
# =====================================================================

@pytest.mark.asyncio
async def test_multi_query_retrieval(mock_vector_store):
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(
        return_value=MagicMock(
            content='["self-attention quadratic scaling", "transformer computational cost", "attention memory complexity"]'
        )
    )
    mq_retriever = MultiQueryRetriever(vector_store=mock_vector_store, llm=mock_llm)
    queries = await mq_retriever.generate_queries("How does attention scale?")
    assert len(queries) >= 3

    result = await mq_retriever.retrieve(query="How does attention scale?", k=2)
    assert result.strategy_used == RAGStrategy.MULTI_QUERY
    assert len(result.chunks) <= 2
    assert result.total_found > 0
    assert result.chunks[0].score <= 1.0


# =====================================================================
# 4. Hybrid Search Tests
# =====================================================================

@pytest.mark.asyncio
async def test_hybrid_search_retrieval(mock_vector_store):
    hybrid = HybridSearchRetriever(vector_store=mock_vector_store, dense_weight=0.6, bm25_weight=0.4)
    result = await hybrid.retrieve(query="Transformer self-attention complexity", k=2)

    assert result.strategy_used == RAGStrategy.HYBRID
    assert len(result.chunks) == 2
    top_chunk = result.chunks[0]
    assert "dense_rank" in top_chunk.metadata
    assert "bm25_rank" in top_chunk.metadata
    assert "fused_rrf_score" in top_chunk.metadata
    assert top_chunk.score <= 1.0


# =====================================================================
# 5. MMR Retrieval Tests
# =====================================================================

@pytest.mark.asyncio
async def test_mmr_retrieval(mock_vector_store):
    mmr = MMRRetriever(vector_store=mock_vector_store, fetch_k=10, lambda_mult=0.6)
    result = await mmr.retrieve(query="attention mechanism", k=2)

    assert result.strategy_used == RAGStrategy.MMR
    assert len(result.chunks) == 2
    assert "mmr" in result.chunks[0].chunk_id or "doc-" in result.chunks[0].chunk_id


# =====================================================================
# 6. Contextual Compression Tests
# =====================================================================

@pytest.mark.asyncio
async def test_contextual_compression_heuristic(sample_retrieved_chunks):
    compressor = ContextualCompressor(relevance_threshold=0.1)
    chunk = sample_retrieved_chunks[0]
    # Chunk content has 1 sentence, let's create a multi-sentence chunk
    multi_sentence_chunk = RetrievedChunk(
        chunk_id="c-multi",
        content="Introduction to deep learning models. The Transformer architecture relies entirely on self-attention mechanisms. It was released in 2017. Weather in Seattle is often rainy.",
        document_id="doc-1",
        filename="paper.pdf",
        page_number=1,
        score=0.9,
    )
    compressed = compressor.compress_chunk_heuristic(
        multi_sentence_chunk, query="Transformer self-attention architecture"
    )
    assert "self-attention" in compressed.content
    assert "Weather in Seattle" not in compressed.content
    assert compressed.metadata["compression_ratio"] < 1.0


# =====================================================================
# 7. Document Reranker Tests
# =====================================================================

@pytest.mark.asyncio
async def test_document_reranker_heuristic(sample_retrieved_chunks):
    reranker = DocumentReranker()
    # Query about GPU training hardware
    reranked = await reranker.rerank(
        query="NVIDIA GPU training hardware and Adam optimizer",
        chunks=sample_retrieved_chunks,
        top_k=2,
        use_llm=False,
    )
    assert len(reranked) == 2
    # chunk-3 mentions 8 NVIDIA P100 GPUs and Adam optimizer, should be ranked 1st
    assert reranked[0].chunk_id == "chunk-3"
    assert "rerank_score" in reranked[0].metadata
    assert reranked[0].metadata["relevance_grade"] in ["relevant", "ambiguous", "irrelevant"]


# =====================================================================
# 8. Parent-Child Retrieval Tests
# =====================================================================

@pytest.mark.asyncio
async def test_parent_child_indexing_and_resolution(mock_vector_store):
    retriever = ParentChildRetriever(
        vector_store=mock_vector_store,
        parent_chunk_size=300,
        parent_overlap=50,
        child_chunk_size=100,
        child_overlap=20,
    )
    full_text = (
        "Section 1: Transformer Overview. The model uses self-attention mechanisms to map dependencies. "
        "Unlike recurrent models, it allows massive parallelization across tokens. "
        "Section 2: Positional Encodings. Fixed sinusoidal functions are added to inject word order."
    )
    parents, children = retriever.prepare_parent_child_documents(
        full_text=full_text,
        document_id="doc-pc-1",
        filename="pc_paper.pdf",
        page_number=1,
        user_id="user-1",
    )
    assert len(parents) >= 1
    assert len(children) >= 1
    assert all("parent_id" in c.metadata for c in children)
    assert all("parent_content" in c.metadata for c in children)


# =====================================================================
# 9. Self-Query Retrieval Tests
# =====================================================================

def test_self_query_heuristic_parsing():
    sq = SelfQueryRetriever()

    # Test single page & filename extraction
    res1 = sq.parse_query_heuristic("What are the conclusions on page 14 of annual_report.pdf?")
    assert res1.extracted_filters.get("page_number") == 14
    assert res1.extracted_filters.get("filename") == "annual_report.pdf"
    assert "conclusions" in res1.semantic_query

    # Test page range extraction
    res2 = sq.parse_query_heuristic("Summarize experimental setup on pages 3 to 7")
    assert res2.extracted_filters.get("page_number") == {"$gte": 3, "$lte": 7}
    assert "experimental setup" in res2.semantic_query


@pytest.mark.asyncio
async def test_self_query_retrieval(mock_vector_store):
    sq = SelfQueryRetriever(vector_store=mock_vector_store)
    result = await sq.retrieve(
        query="Tell me about self-attention on page 3 of attention.pdf",
        user_id="user-42",
        k=2,
    )
    assert result.strategy_used == RAGStrategy.SELF_QUERY
    assert len(result.chunks) > 0


# =====================================================================
# 10. Corrective RAG (CRAG) Tests
# =====================================================================

@pytest.mark.asyncio
async def test_crag_grading_and_evaluation(mock_vector_store):
    crag = CorrectiveRAG(vector_store=mock_vector_store)

    # Relevant chunk
    chunk_rel = RetrievedChunk(
        chunk_id="c1",
        content="The self-attention mechanism computes attention weights via scaled dot-product formula.",
        document_id="d1",
        filename="f1.pdf",
        page_number=1,
        score=0.9,
    )
    score_rel = await crag.grade_chunk("How is scaled dot product self-attention computed?", chunk_rel)
    assert score_rel.grade == DocumentRelevanceGrade.RELEVANT

    # Irrelevant chunk
    chunk_irrel = RetrievedChunk(
        chunk_id="c2",
        content="Chocolate cake recipes require flour, sugar, cocoa powder, and eggs baked at 350 degrees.",
        document_id="d2",
        filename="f2.pdf",
        page_number=1,
        score=0.1,
    )
    score_irrel = await crag.grade_chunk("How is scaled dot product self-attention computed?", chunk_irrel)
    assert score_irrel.grade == DocumentRelevanceGrade.IRRELEVANT


@pytest.mark.asyncio
async def test_crag_web_fallback_when_insufficient():
    mock_empty_store = MagicMock()
    mock_empty_store.similarity_search_with_score = AsyncMock(return_value=[])

    mock_web = MagicMock()
    mock_web._arun = AsyncMock(return_value="[DuckDuckGo] Transformers are deep learning architectures.")

    crag = CorrectiveRAG(vector_store=mock_empty_store, web_search_tool=mock_web)
    result = await crag.retrieve_and_correct(query="Latest quantum computing breakthroughs", allow_web_fallback=True)

    assert result.strategy_used == RAGStrategy.CRAG
    assert result.fallback_applied is True
    assert len(result.chunks) == 1
    assert "web" in result.chunks[0].filename.lower()


# =====================================================================
# 11. Retrieval Evaluation Tests
# =====================================================================

def test_retrieval_evaluation_citation_precision(sample_retrieved_chunks):
    evaluator = RetrievalEvaluator()

    answer_valid = (
        "Self-attention allows the model to compute representations [Source: attention_paper.pdf, Page: 2]. "
        "Multi-head attention attends to different subspaces [Source: attention_paper.pdf, Page: 4]."
    )
    prec = evaluator.evaluate_citation_precision(answer_valid, sample_retrieved_chunks)
    assert prec == 1.0

    answer_fake_source = (
        "Transformers are fast [Source: fake_document.pdf, Page: 99]."
    )
    prec_fake = evaluator.evaluate_citation_precision(answer_fake_source, sample_retrieved_chunks)
    assert prec_fake == 0.0


@pytest.mark.asyncio
async def test_retrieval_evaluation_metrics_heuristic(sample_retrieved_chunks):
    evaluator = RetrievalEvaluator()
    answer = "The Transformer relies on self-attention mechanisms [Source: attention_paper.pdf, Page: 2]."
    metrics = await evaluator.evaluate(
        query="What mechanism does the Transformer rely on?",
        chunks=sample_retrieved_chunks,
        answer=answer,
        use_llm=False,
    )
    assert metrics.context_relevance > 0.0
    assert metrics.context_sufficiency > 0.0
    assert metrics.citation_precision == 1.0
    assert metrics.faithfulness_score > 0.0
    assert 0.0 <= metrics.overall_score <= 1.0


# =====================================================================
# 12. Advanced RAG Orchestrator Tests
# =====================================================================

@pytest.mark.asyncio
async def test_orchestrator_auto_select_strategy():
    orch = AdvancedRAGOrchestrator()
    assert orch.auto_select_strategy("What does page 4 of paper.pdf describe?") == RAGStrategy.SELF_QUERY
    assert orch.auto_select_strategy("What about the other one?") == RAGStrategy.QUERY_REWRITE
    assert orch.auto_select_strategy("Compare the various perspectives on this topic") == RAGStrategy.MULTI_QUERY
    assert orch.auto_select_strategy("Verify accuracy and confirm if claim is true") == RAGStrategy.CRAG
    assert orch.auto_select_strategy("What is an attention matrix?") == RAGStrategy.BASIC


@pytest.mark.asyncio
async def test_orchestrator_answer_with_advanced_rag(mock_vector_store):
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(
        return_value=MagicMock(
            content="The Transformer self-attention complexity is quadratic [Source: attention.pdf, Page: 3]."
        )
    )

    orch = AdvancedRAGOrchestrator(vector_store=mock_vector_store, llm=mock_llm)
    result = await orch.answer_with_advanced_rag(
        query="What is the computational complexity of self-attention?",
        strategy=RAGStrategy.BASIC,
    )

    assert "quadratic" in result["answer"]
    assert len(result["sources"]) >= 1
    assert result["evaluation"] is not None
    assert result["evaluation"]["citation_precision"] == 1.0


@pytest.mark.asyncio
async def test_crag_ambiguous_rewriting_path():
    """Verify that ambiguous retrieval triggers query rewriting and re-retrieval."""
    mock_store = MagicMock()
    # First search returns ambiguous chunk
    mock_store.similarity_search_with_score = AsyncMock(
        side_effect=[
            [
                (
                    Document(
                        page_content="Some partial background information on neural representations.",
                        metadata={"chunk_id": "c-amb-1", "document_id": "d1", "filename": "f1.pdf", "page_number": 1},
                    ),
                    0.4,
                )
            ],
            [
                (
                    Document(
                        page_content="Exact answer: Transformer self-attention computes scaled dot product representations.",
                        metadata={"chunk_id": "c-rel-2", "document_id": "d1", "filename": "f1.pdf", "page_number": 2},
                    ),
                    0.95,
                )
            ],
        ]
    )

    mock_rewriter = MagicMock()
    mock_rewriter.rewrite_query = AsyncMock(return_value="Transformer self-attention scaled dot product")

    crag = CorrectiveRAG(
        vector_store=mock_store,
        query_rewriter=mock_rewriter,
    )

    result = await crag.retrieve_and_correct(
        query="Tell me about attention representations in transformers",
        allow_web_fallback=False,
    )

    assert result.strategy_used == RAGStrategy.CRAG
    assert result.rewritten_queries == ["Transformer self-attention scaled dot product"]
    assert len(result.chunks) >= 1


@pytest.mark.asyncio
async def test_orchestrator_all_strategies(mock_vector_store):
    """Test that all 11 strategies can be executed via the unified orchestrator."""
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(
        return_value=MagicMock(content='["variation 1", "variation 2"]')
    )

    orch = AdvancedRAGOrchestrator(vector_store=mock_vector_store, llm=mock_llm)

    strategies_to_test = [
        RAGStrategy.BASIC,
        RAGStrategy.MULTI_QUERY,
        RAGStrategy.QUERY_REWRITE,
        RAGStrategy.HYBRID,
        RAGStrategy.MMR,
        RAGStrategy.CONTEXTUAL_COMPRESSION,
        RAGStrategy.RERANKING,
        RAGStrategy.PARENT_CHILD,
        RAGStrategy.METADATA_FILTERING,
        RAGStrategy.SELF_QUERY,
        RAGStrategy.CRAG,
    ]

    for strat in strategies_to_test:
        res = await orch.retrieve(
            query="Transformer self-attention complexity",
            strategy=strat,
            k=2,
        )
        assert res.strategy_used == strat
        assert isinstance(res.chunks, list)


@pytest.mark.asyncio
async def test_orchestrator_answer_insufficient_info():
    """Verify clean insufficient information response when no chunks are found."""
    empty_store = MagicMock()
    empty_store.similarity_search_with_score = AsyncMock(return_value=[])

    orch = AdvancedRAGOrchestrator(vector_store=empty_store)
    result = await orch.answer_with_advanced_rag(
        query="What is quantum gravity?",
        strategy=RAGStrategy.BASIC,
    )

    assert "sufficient information" in result["answer"].lower()
    assert result["sources"] == []
    assert result["evaluation"]["faithfulness_score"] == 1.0


@pytest.mark.asyncio
async def test_document_search_tool_with_advanced_strategy(mock_vector_store):
    """Verify DocumentSearchTool can execute advanced RAG strategies."""
    from app.tools.document_search import DocumentSearchTool

    with patch("app.rag.advanced.orchestrator.get_vector_store", return_value=mock_vector_store):
        tool = DocumentSearchTool()
        output = await tool._arun(
            query="Transformer self-attention complexity",
            strategy="hybrid",
        )
        assert "hybrid strategy" in output.lower()
        assert "[Source:" in output
