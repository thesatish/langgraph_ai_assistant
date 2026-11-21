"""Evaluation Service providing high-level benchmark orchestration and reporting."""

from typing import Any, Callable, Dict, List, Optional
from app.evaluation.datasets import (
    RESEARCH_RAG_DATASET,
    TOOL_ROUTING_DATASET,
    get_default_datasets,
)
from app.evaluation.runner import EvaluationRunner
from app.evaluation.schemas import BenchmarkReport, EvaluationDataset, SampleEvaluationResult


class EvaluationService:
    """Central service managing evaluation benchmarks, metrics, and regression testing."""

    def __init__(self) -> None:
        self.runner = EvaluationRunner()

    def get_datasets(self) -> List[EvaluationDataset]:
        """Return all available benchmark datasets."""
        return get_default_datasets()

    async def evaluate_rag_system(
        self,
        invoker: Callable[[str], Any],
        dataset: Optional[EvaluationDataset] = None,
    ) -> BenchmarkReport:
        """Run standard RAG precision, recall, faithfulness, and citation evaluation."""
        target_dataset = dataset or RESEARCH_RAG_DATASET
        return await self.runner.run_benchmark(target_dataset, invoker)

    async def evaluate_tool_routing(
        self,
        invoker: Callable[[str], Any],
        dataset: Optional[EvaluationDataset] = None,
    ) -> BenchmarkReport:
        """Run tool selection accuracy and intent routing evaluation."""
        target_dataset = dataset or TOOL_ROUTING_DATASET
        return await self.runner.run_benchmark(target_dataset, invoker)

    async def run_dataset_benchmark(
        self,
        dataset: EvaluationDataset,
        invoker: Optional[Callable[[str], Any]] = None,
    ) -> BenchmarkReport:
        """Run benchmark on dataset using provided or default mock invoker."""
        if invoker is None:
            async def _default_invoker(query: str) -> Dict[str, Any]:
                for s in dataset.samples:
                    if s.query.strip().lower() == query.strip().lower():
                        return {
                            "answer": s.ground_truth_answer or "Information verified.",
                            "contexts": s.reference_contexts or [],
                            "tools": s.expected_tools or [],
                            "citations": s.expected_citations or [],
                        }
                return {"answer": "No information.", "contexts": [], "tools": [], "citations": []}
            invoker = _default_invoker
        return await self.runner.run_benchmark(dataset, invoker)


_default_evaluation_service: Optional[EvaluationService] = None


def get_evaluation_service() -> EvaluationService:
    """Dependency injection helper returning singleton EvaluationService."""
    global _default_evaluation_service
    if _default_evaluation_service is None:
        _default_evaluation_service = EvaluationService()
    return _default_evaluation_service

