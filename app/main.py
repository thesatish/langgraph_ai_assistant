"""FastAPI main application entry point, lifespan, CORS, and UI router."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.dependencies import init_api_databases
from app.api.router import api_router
from app.api.routes_health import router as health_router
from app.config.settings import get_settings
from app.core.exceptions import AppException, RateLimitExceededError
from app.core.logging import logger


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifecycle management for database initialization and directory readiness."""
    logger.info("Initializing Intelligent AI Research Assistant backend...")
    settings = get_settings()

    # Ensure required data directories exist
    Path("./data").mkdir(parents=True, exist_ok=True)
    Path("./data/uploads").mkdir(parents=True, exist_ok=True)
    Path(settings.CHROMA_PERSIST_DIRECTORY).mkdir(parents=True, exist_ok=True)

    # Initialize SQLite tables (users, documents catalog, audit records)
    init_api_databases()

    logger.info("Database and storage directories initialized successfully.")
    yield
    logger.info("Shutting down Intelligent AI Research Assistant backend.")


# Initialize FastAPI instance
settings = get_settings()
app = FastAPI(
    title="Intelligent AI Research Assistant API",
    description="Production-grade Multi-Agent RAG, Observability, and Evaluation Platform with LangGraph & ChromaDB.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include REST API Sub-routers
app.include_router(api_router)
app.include_router(health_router)


# Global Exception Handlers
@app.exception_handler(RateLimitExceededError)
async def rate_limit_handler(request: Request, exc: RateLimitExceededError) -> JSONResponse:
    logger.warning(f"Rate limit exceeded on {request.url.path}: {exc}")
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={"error": "RateLimitExceeded", "detail": str(exc)},
    )


@app.exception_handler(AppException)
async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    logger.error(f"Application error on {request.url.path}: {exc.message}")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.__class__.__name__, "detail": exc.message, "details": exc.details},
    )


# Web UI Endpoints
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
async def get_web_ui() -> HTMLResponse:
    """Serve the interactive Single Page Application UI."""
    ui_path = Path(__file__).parent / "ui" / "index.html"
    if ui_path.exists():
        html_content = ui_path.read_text(encoding="utf-8")
    else:
        html_content = "<h1>Intelligent AI Research Assistant UI</h1><p>API is operational.</p>"
    return HTMLResponse(content=html_content)


# Mount Angular Production Dashboard if compiled
angular_dist_dir = Path(__file__).resolve().parent.parent / "frontend" / "dist" / "frontend" / "browser"
if angular_dist_dir.exists():
    app.mount("/dashboard", StaticFiles(directory=str(angular_dist_dir), html=True), name="angular_dashboard")


