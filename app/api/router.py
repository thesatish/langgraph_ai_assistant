"""Aggregated API router connecting all sub-domain endpoints."""

from fastapi import APIRouter

from app.api.routes_auth import router as auth_router
from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_health import router as health_router
from app.api.routes_multi_agent import router as multi_agent_router
from app.api.routes_telemetry import router as telemetry_router

api_router = APIRouter(prefix="/api")

# Register sub-routers
api_router.include_router(auth_router)
api_router.include_router(documents_router)
api_router.include_router(chat_router)
api_router.include_router(multi_agent_router)
api_router.include_router(telemetry_router)
api_router.include_router(health_router)

