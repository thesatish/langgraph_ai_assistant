"""Benchmark Evaluation Runner executing Ragas-compatible metrics across test datasets."""

import asyncio
import time
from typing import Any, Callable, Dict, List, Optional

from app.core.logging import logger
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
from app.evaluation.schemas import (
    BenchmarkReport,
    EvaluationDataset,
    EvaluationSample,
    SampleEvaluationResult,
)


class EvaluationRunner:
    """Executes evaluation benchmarks across dataset samples and generates comprehensive reports."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def evaluate_sample_predictions(
        sample: EvaluationSample,
        retrieved_contexts: List[str],
        generated_answer: str,
        selected_tools: Optional[List[str]] = None,
        citations: Optional[List[Dict[str, Any]]] = None,
        latency_seconds: float = 0.0,
    ) -> SampleEvaluationResult:
        """Evaluate a single test case prediction across all 8 metrics."""
        tools = selected_tools or []
        cites = citations or []

        # 1. Retrieval Relevance
        ret_rel = compute_retrieval_relevance(sample.query, retrieved_contexts)

        # 2. Answer Relevance
        ans_rel = compute_answer_relevance(sample.query, generated_answer)

        # 3. Faithfulness
        faith = compute_faithfulness(generated_answer, retrieved_contexts)

        # 4. Context Precision
        ctx_prec = compute_context_precision(sample.reference_contexts, retrieved_contexts)

        # 5. Context Recall
        ctx_rec = compute_context_recall(sample.ground_truth_answer, retrieved_contexts)

        # 6. Citation Correctness
        reference_citations = sample.expected_citations or cites
        cit_corr = compute_citation_correctness(generated_answer, reference_citations)

        # 7. Tool Selection Accuracy
        tool_acc = compute_tool_selection_accuracy(sample.expected_tools, tools)

        # 8. Composite Overall Score
        metrics_dict = {
            "retrieval_relevance": ret_rel,
            "answer_relevance": ans_rel,
            "faithfulness": faith,
            "context_precision": ctx_prec,
            "context_recall": ctx_rec,
            "citation_correctness": cit_corr,
            "tool_selection_accuracy": tool_acc,
        }
        overall = compute_composite_score(metrics_dict)

        return SampleEvaluationResult(
            sample_id=sample.sample_id,
            query=sample.query,
            retrieved_contexts=retrieved_contexts,
            generated_answer=generated_answer,
            selected_tools=tools,
            citations=cites,
            retrieval_relevance=ret_rel,
            answer_relevance=ans_rel,
            faithfulness=faith,
            context_precision=ctx_prec,
            context_recall=ctx_rec,
            citation_correctness=cit_corr,
            tool_selection_accuracy=tool_acc,
            latency_seconds=round(latency_seconds, 4),
            overall_score=overall,
        )

    async def run_benchmark(
        self,
        dataset: EvaluationDataset,
        system_invoker: Callable[[str], Any],
    ) -> BenchmarkReport:
        """Execute a benchmark dataset against a system invoker callable.

        system_invoker signature: async (query: str) -> dict with keys:
            - answer: str
            - contexts: List[str]
            - tools: List[str]
            - citations: List[dict]
        """
        sample_results: List[SampleEvaluationResult] = []
        logger.info(
            f"Starting evaluation benchmark '{dataset.name}' with {len(dataset.samples)} samples"
        )

        for sample in dataset.samples:
            t0 = time.perf_counter()
            try:
                if asyncio.iscoroutinefunction(system_invoker):
                    out = await system_invoker(sample.query)
                else:
                    out = system_invoker(sample.query)
                elapsed = time.perf_counter() - t0

                res = self.evaluate_sample_predictions(
                    sample=sample,
                    retrieved_contexts=out.get("contexts", []),
                    generated_answer=out.get("answer", ""),
                    selected_tools=out.get("tools", []),
                    citations=out.get("citations", []),
                    latency_seconds=elapsed,
                )
            except Exception as e:
                elapsed = time.perf_counter() - t0
                logger.error(f"Sample '{sample.sample_id}' failed: {e}")
                res = SampleEvaluationResult(
                    sample_id=sample.sample_id,
                    query=sample.query,
                    generated_answer=f"Error: {e}",
                    latency_seconds=elapsed,
                )

            sample_results.append(res)

        total = max(1, len(sample_results))
        report = BenchmarkReport(
            benchmark_name=dataset.name,
            total_samples=len(sample_results),
            mean_retrieval_relevance=round(sum(r.retrieval_relevance for r in sample_results) / total, 3),
            mean_answer_relevance=round(sum(r.answer_relevance for r in sample_results) / total, 3),
            mean_faithfulness=round(sum(r.faithfulness for r in sample_results) / total, 3),
            mean_context_precision=round(sum(r.context_precision for r in sample_results) / total, 3),
            mean_context_recall=round(sum(r.context_recall for r in sample_results) / total, 3),
            mean_citation_correctness=round(sum(r.citation_correctness for r in sample_results) / total, 3),
            mean_tool_selection_accuracy=round(sum(r.tool_selection_accuracy for r in sample_results) / total, 3),
            mean_latency_seconds=round(sum(r.latency_seconds for r in sample_results) / total, 3),
            mean_overall_score=round(sum(r.overall_score for r in sample_results) / total, 3),
            sample_results=sample_results,
        )

        logger.info(
            f"Benchmark '{dataset.name}' completed. Overall Score: {report.mean_overall_score:.3f}"
        )
        return report

