"""Data models and schemas for Ragas-compatible Evaluation, Benchmarks, and Datasets."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


class EvaluationSample(BaseModel):
    """Individual test sample for evaluation."""

    sample_id: str
    query: str
    ground_truth_answer: Optional[str] = None
    reference_contexts: Optional[List[str]] = None
    expected_tools: Optional[List[str]] = None
    expected_citations: Optional[List[Dict[str, Any]]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvaluationDataset(BaseModel):
    """Collection of evaluation samples."""

    name: str
    description: str
    samples: List[EvaluationSample] = Field(default_factory=list)


class SampleEvaluationResult(BaseModel):
    """Detailed evaluation metrics for a single sample."""

    sample_id: str
    query: str
    retrieved_contexts: List[str] = Field(default_factory=list)
    generated_answer: str = ""
    selected_tools: List[str] = Field(default_factory=list)
    citations: List[Dict[str, Any]] = Field(default_factory=list)

    # Core 8 evaluation metrics
    retrieval_relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    answer_relevance: float = Field(default=0.0, ge=0.0, le=1.0)
    faithfulness: float = Field(default=0.0, ge=0.0, le=1.0)
    context_precision: float = Field(default=0.0, ge=0.0, le=1.0)
    context_recall: float = Field(default=0.0, ge=0.0, le=1.0)
    citation_correctness: float = Field(default=0.0, ge=0.0, le=1.0)
    tool_selection_accuracy: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_seconds: float = Field(default=0.0, ge=0.0)

    overall_score: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator(
        "retrieval_relevance",
        "answer_relevance",
        "faithfulness",
        "context_precision",
        "context_recall",
        "citation_correctness",
        "tool_selection_accuracy",
        "overall_score",
        mode="before",
    )
    @classmethod
    def clamp_metric(cls, v: Any) -> float:
        try:
            val = float(v)
            return max(0.0, min(1.0, val))
        except (ValueError, TypeError):
            return 0.5


class BenchmarkReport(BaseModel):
    """Aggregated benchmark report across all test cases."""

    benchmark_name: str
    total_samples: int
    mean_retrieval_relevance: float
    mean_answer_relevance: float
    mean_faithfulness: float
    mean_context_precision: float
    mean_context_recall: float
    mean_citation_correctness: float
    mean_tool_selection_accuracy: float
    mean_latency_seconds: float
    mean_overall_score: float

    sample_results: List[SampleEvaluationResult] = Field(default_factory=list)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_markdown(self) -> str:
        """Render human-readable markdown table summary."""
        lines = [
            f"# Benchmark Report: {self.benchmark_name}",
            f"**Timestamp:** {self.timestamp} | **Total Test Samples:** {self.total_samples}",
            "",
            "## Summary Metrics",
            "| Metric | Score | Target Status |",
            "| :--- | :--- | :--- |",
            f"| **Retrieval Relevance** | {self.mean_retrieval_relevance:.3f} | {'✅ Pass' if self.mean_retrieval_relevance >= 0.7 else '⚠️ Attention'} |",
            f"| **Answer Relevance** | {self.mean_answer_relevance:.3f} | {'✅ Pass' if self.mean_answer_relevance >= 0.7 else '⚠️ Attention'} |",
            f"| **Faithfulness** | {self.mean_faithfulness:.3f} | {'✅ Pass' if self.mean_faithfulness >= 0.8 else '⚠️ Attention'} |",
            f"| **Context Precision** | {self.mean_context_precision:.3f} | {'✅ Pass' if self.mean_context_precision >= 0.7 else '⚠️ Attention'} |",
            f"| **Context Recall** | {self.mean_context_recall:.3f} | {'✅ Pass' if self.mean_context_recall >= 0.7 else '⚠️ Attention'} |",
            f"| **Citation Correctness** | {self.mean_citation_correctness:.3f} | {'✅ Pass' if self.mean_citation_correctness >= 0.8 else '⚠️ Attention'} |",
            f"| **Tool Selection Accuracy** | {self.mean_tool_selection_accuracy:.3f} | {'✅ Pass' if self.mean_tool_selection_accuracy >= 0.8 else '⚠️ Attention'} |",
            f"| **Mean Latency** | {self.mean_latency_seconds:.2f}s | {'✅ Pass' if self.mean_latency_seconds <= 5.0 else '⚠️ Slow'} |",
            f"| **Overall Composite Score** | {self.mean_overall_score:.3f} | {'🏆 Excellent' if self.mean_overall_score >= 0.8 else '✅ Good'} |",
            "",
        ]
        return "\n".join(lines)

