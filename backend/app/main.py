"""
FastAPI application entry point.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db.database import create_tables
from app.api.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle."""
    logger.info("Starting Mega AI — creating DB tables …")
    await create_tables()

    # Build RAG index (lazy but warm it up at startup)
    try:
        from app.knowledge.index import rag_index
        rag_index.build()
        logger.info("RAG index ready.")
    except Exception as exc:
        logger.warning("RAG index build failed (will retry on first request): %s", exc)

    logger.info(
        "Mega AI ready | model=%s | mock_mode=%s",
        settings.OPENAI_MODEL,
        not bool(settings.OPENAI_API_KEY),
    )
    yield
    logger.info("Mega AI shutting down.")


app = FastAPI(
    title="Mega AI — Multi-Agent LLM Orchestration",
    description=(
        "Production-grade multi-agent system with self-improving evaluation loop, "
        "dynamic tool orchestration, and adversarial robustness testing."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
origins = settings.CORS_ORIGINS.split(",") if "," in settings.CORS_ORIGINS else [settings.CORS_ORIGINS]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routes
app.include_router(router)


@app.get("/health", tags=["ops"])
async def health():
    return {"status": "ok", "version": "1.0.0"}
