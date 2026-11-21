"""Evaluation Framework Package for RAG, Tool Accuracy, Faithfulness, and Latency Benchmarking."""

from app.evaluation.datasets import (
    RESEARCH_RAG_DATASET,
    TOOL_ROUTING_DATASET,
    get_default_datasets,
)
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
from app.evaluation.schemas import (
    BenchmarkReport,
    EvaluationDataset,
    EvaluationSample,
    SampleEvaluationResult,
)
from app.evaluation.service import (
    EvaluationService,
    get_evaluation_service,
)

__all__ = [
    "BenchmarkReport",
    "EvaluationDataset",
    "EvaluationRunner",
    "EvaluationSample",
    "EvaluationService",
    "RESEARCH_RAG_DATASET",
    "SampleEvaluationResult",
    "TOOL_ROUTING_DATASET",
    "compute_answer_relevance",
    "compute_citation_correctness",
    "compute_composite_score",
    "compute_context_precision",
    "compute_context_recall",
    "compute_faithfulness",
    "compute_retrieval_relevance",
    "compute_tool_selection_accuracy",
    "get_default_datasets",
    "get_evaluation_service",
]

