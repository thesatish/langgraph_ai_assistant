"""System health check and readiness routes."""

from datetime import datetime, timezone
from fastapi import APIRouter, Depends

from app.api.schemas import HealthResponse
from app.observability.service import ObservabilityService, get_observability_service

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
@router.get("/api/health", response_model=HealthResponse)
async def health_check(
    observability_service: ObservabilityService = Depends(get_observability_service),
) -> HealthResponse:
    """System health check verifying primary/fallback LLMs, vector database, and caching."""
    health_stat = await observability_service.check_health()
    return HealthResponse(
        status=health_stat.status,
        version="1.0.0",
        timestamp=datetime.now(timezone.utc).isoformat(),
        details=health_stat.details,
    )

