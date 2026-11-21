"""Telemetry and Evaluation Benchmark routes."""

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_current_user_id
from app.api.schemas import BenchmarkRequest, BenchmarkResponse, TelemetryResponse
from app.core.logging import logger
from app.evaluation.datasets import RESEARCH_RAG_DATASET, TOOL_ROUTING_DATASET
from app.evaluation.service import EvaluationService, get_evaluation_service
from app.observability.service import ObservabilityService, get_observability_service

router = APIRouter(prefix="", tags=["Telemetry & Evaluation"])


@router.get("/telemetry/metrics", response_model=TelemetryResponse)
async def get_telemetry_metrics(
    current_user_id: str = Depends(get_current_user_id),
    observability_service: ObservabilityService = Depends(get_observability_service),
) -> TelemetryResponse:
    """Retrieve user token usage, financial cost, cache performance, and rate limit telemetry."""
    usage = observability_service.get_user_usage_summary(current_user_id)
    cache_m = observability_service.get_cache_metrics()
    rate_stat = observability_service.check_rate_limit(current_user_id)

    return TelemetryResponse(
        user_id=current_user_id,
        prompt_tokens=usage.total_prompt_tokens,
        completion_tokens=usage.total_completion_tokens,
        total_tokens=usage.total_tokens,
        estimated_cost_usd=usage.total_cost_usd,
        total_requests=usage.total_requests,
        cache_hits=cache_m.hits,
        cache_misses=cache_m.misses,
        hit_ratio=cache_m.hit_ratio,
        rate_limit_remaining=rate_stat.remaining_requests,
    )


@router.post("/eval/benchmark", response_model=BenchmarkResponse)
async def run_evaluation_benchmark(
    request: BenchmarkRequest,
    current_user_id: str = Depends(get_current_user_id),
    eval_service: EvaluationService = Depends(get_evaluation_service),
) -> BenchmarkResponse:
    """Trigger an evaluation run computing 8 Ragas-compatible metrics across the test dataset."""
    logger.info(f"Running evaluation benchmark '{request.dataset_name}' requested by user '{current_user_id}'")

    dataset = (
        TOOL_ROUTING_DATASET
        if request.dataset_name == "tool_routing_benchmark"
        else RESEARCH_RAG_DATASET
    )

    try:
        report = await eval_service.run_dataset_benchmark(dataset)
    except Exception as e:
        logger.error(f"Evaluation benchmark failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Benchmark execution failed: {e}",
        )

    return BenchmarkResponse(
        benchmark_name=report.benchmark_name,
        total_samples=report.total_samples,
        mean_overall_score=report.mean_overall_score,
        metrics={
            "retrieval_relevance": report.mean_retrieval_relevance,
            "answer_relevance": report.mean_answer_relevance,
            "faithfulness": report.mean_faithfulness,
            "context_precision": report.mean_context_precision,
            "context_recall": report.mean_context_recall,
            "citation_correctness": report.mean_citation_correctness,
            "tool_selection_accuracy": report.mean_tool_selection_accuracy,
            "composite_overall_score": report.mean_overall_score,
        },
        report_markdown=report.to_markdown(),
    )

