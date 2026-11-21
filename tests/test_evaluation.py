"""Unit tests for Phase 12: Evaluation and Benchmarking features.

Tests:
1. Retrieval relevance metric computation.
2. Answer relevance metric computation.
3. Faithfulness metric computation (anti-hallucination penalty).
4. Rank-weighted context precision (ContextPrecision@K).
5. Context recall metric against ground truth.
6. Citation correctness evaluation against valid chunk metadata.
7. Tool selection accuracy (Jaccard set comparison).
8. Composite overall scoring formula.
9. Benchmark report aggregation and Markdown rendering.
10. EvaluationRunner executing benchmark datasets.
"""

from typing import Any, Dict
import pytest

from app.evaluation.datasets import RESEARCH_RAG_DATASET, TOOL_ROUTING_DATASET
from app.evaluation.metrics import (
    compute_answer_relevance,
    compute_citation_correctness,
    compute_composite_score,
    compute_context_precision,
    compute_context_recall,
    compute_faithfulness,
    compute_retrieval_relevance,
    compute_tool_selection_accuracy,
)
from app.evaluation.runner import EvaluationRunner
from app.evaluation.schemas import EvaluationSample
from app.evaluation.service import EvaluationService


# =====================================================================
# 1. Metric Unit Tests
# =====================================================================

def test_compute_retrieval_relevance():
    query = "self-attention computational complexity"
    good_ctx = ["The self-attention computational complexity is quadratic with sequence length."]
    bad_ctx = ["Chocolate chip cookies require baking at 350 degrees."]

    assert compute_retrieval_relevance(query, good_ctx) == 1.0
    assert compute_retrieval_relevance(query, bad_ctx) == 0.0
    assert compute_retrieval_relevance(query, []) == 0.0


def test_compute_answer_relevance():
    # Calculation query
    q_calc = "What is 25% of 5000?"
    a_calc = "25% of 5000 is 1250."
    assert compute_answer_relevance(q_calc, a_calc) >= 0.85

    # Disclaimer on out of scope
    q_disclaimer = "What is the quantum teleportation fidelity?"
    a_disclaimer = "The uploaded documents do not contain sufficient information to answer this question."
    assert compute_answer_relevance(q_disclaimer, a_disclaimer) == 1.0


def test_compute_faithfulness():
    ctx = ["The Transformer was introduced in 2017 by Vaswani et al. It uses 8 attention heads."]
    grounded_ans = "The Transformer was introduced in 2017 [Source: paper.pdf, Page: 1]."
    hallucinated_ans = "The Transformer was created in 1995 by Albert Einstein with 500 quantum qubits."

    faith_good = compute_faithfulness(grounded_ans, ctx)
    faith_bad = compute_faithfulness(hallucinated_ans, ctx)
    assert faith_good > faith_bad
    assert faith_good >= 0.8


def test_compute_context_precision_rank_weighted():
    # Ground truth reference concepts
    refs = ["Transformer self-attention complexity is quadratic O(n^2)."]

    # Candidate 1: Relevant chunk is ranked 1st
    top_ranked = [
        "Self-attention complexity is quadratic O(n^2).",
        "Weather in London is rainy today.",
    ]
    prec_top = compute_context_precision(refs, top_ranked)

    # Candidate 2: Relevant chunk is ranked 2nd
    bottom_ranked = [
        "Weather in London is rainy today.",
        "Self-attention complexity is quadratic O(n^2).",
    ]
    prec_bottom = compute_context_precision(refs, bottom_ranked)

    # Context precision@K must be strictly higher when relevant document is ranked at the top!
    assert prec_top > prec_bottom
    assert prec_top == 1.0


def test_compute_context_recall():
    gt = "Training used 8 NVIDIA P100 GPUs with Adam optimizer."
    ctx_full = ["Training was performed on 8 NVIDIA P100 GPUs using the Adam optimizer."]
    ctx_empty = ["No information available."]

    assert compute_context_recall(gt, ctx_full) >= 0.8
    assert compute_context_recall(gt, ctx_empty) == 0.0


def test_compute_citation_correctness():
    retrieved_chunks = [
        {"filename": "attention.pdf", "page_number": 3},
        {"filename": "attention.pdf", "page_number": 7},
    ]

    valid_answer = (
        "Self-attention complexity is quadratic [Source: attention.pdf, Page: 3]. "
        "Training used 8 GPUs [Source: attention.pdf, Page: 7]."
    )
    assert compute_citation_correctness(valid_answer, retrieved_chunks) == 1.0

    fake_answer = (
        "Self-attention complexity is quadratic [Source: fake_document.pdf, Page: 99]."
    )
    assert compute_citation_correctness(fake_answer, retrieved_chunks) == 0.0


def test_compute_tool_selection_accuracy():
    assert compute_tool_selection_accuracy(["calculator"], ["calculator"]) == 1.0
    assert compute_tool_selection_accuracy(["weather_tool"], ["calculator"]) == 0.0
    assert compute_tool_selection_accuracy([], []) == 1.0
    assert compute_tool_selection_accuracy(["calculator", "datetime_tool"], ["calculator"]) == 0.5


def test_composite_scoring():
    perfect_metrics = {
        "retrieval_relevance": 1.0,
        "answer_relevance": 1.0,
        "faithfulness": 1.0,
        "context_precision": 1.0,
        "context_recall": 1.0,
        "citation_correctness": 1.0,
        "tool_selection_accuracy": 1.0,
    }
    score = compute_composite_score(perfect_metrics)
    assert score == 1.0


# =====================================================================
# 2. Benchmark Runner & Reporting Tests
# =====================================================================

@pytest.mark.asyncio
async def test_evaluation_runner_benchmark():
    runner = EvaluationRunner()

    async def mock_rag_invoker(query: str) -> Dict[str, Any]:
        q_lower = query.lower()
        if "quantum" in q_lower:
            return {
                "answer": "The uploaded documents do not contain sufficient information to answer this question.",
                "contexts": [],
                "tools": ["document_search"],
                "citations": [],
            }
        elif "multi-head" in q_lower:
            return {
                "answer": "Multi-head attention improves representation subspaces [Source: attention.pdf, Page: 4].",
                "contexts": ["Multi-head attention allows the model to attend to different representation subspaces."],
                "tools": ["document_search"],
                "citations": [{"filename": "attention.pdf", "page_number": 4}],
            }
        elif "hardware" in q_lower or "optimizer" in q_lower:
            return {
                "answer": "Training used 8 NVIDIA P100 GPUs with Adam optimizer [Source: attention.pdf, Page: 7].",
                "contexts": ["Training was conducted on 8 NVIDIA P100 GPUs with Adam optimizer beta1=0.9."],
                "tools": ["document_search"],
                "citations": [{"filename": "attention.pdf", "page_number": 7}],
            }
        return {
            "answer": "Self-attention has computational complexity O(n^2 * d) [Source: attention.pdf, Page: 3].",
            "contexts": ["Self-attention has computational complexity O(n^2 * d) where n is sequence length."],
            "tools": ["document_search"],
            "citations": [{"filename": "attention.pdf", "page_number": 3}],
        }

    report = await runner.run_benchmark(RESEARCH_RAG_DATASET, mock_rag_invoker)
    assert report.total_samples == len(RESEARCH_RAG_DATASET.samples)
    assert report.mean_faithfulness >= 0.8
    assert report.mean_citation_correctness >= 0.8
    assert report.mean_overall_score >= 0.7

    md_table = report.to_markdown()
    assert "| Metric | Score |" in md_table
    assert "Retrieval Relevance" in md_table


@pytest.mark.asyncio
async def test_evaluation_service():
    service = EvaluationService()
    datasets = service.get_datasets()
    assert len(datasets) >= 2

    # Run tool routing evaluation
    async def mock_tool_invoker(query: str) -> Dict[str, Any]:
        if "25%" in query:
            return {"answer": "1250", "tools": ["calculator"]}
        elif "weather" in query.lower():
            return {"answer": "Sunny in Delhi", "tools": ["weather_tool"]}
        elif "page 4" in query.lower():
            return {"answer": "Passage on page 4", "tools": ["document_search"]}
        else:
            return {"answer": "LangGraph is an agentic framework", "tools": []}

    report = await service.evaluate_tool_routing(mock_tool_invoker)
    assert report.mean_tool_selection_accuracy == 1.0
