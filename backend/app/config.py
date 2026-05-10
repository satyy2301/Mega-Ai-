from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── LLM ──────────────────────────────────────────
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"
    OPENAI_BASE_URL: str = ""

    # ── Database ─────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://mega:megapass@postgres:5432/mega_ai"
    DATABASE_URL_SYNC: str = "postgresql://mega:megapass@postgres:5432/mega_ai"

    # ── Redis / Celery ────────────────────────────────
    REDIS_URL: str = "redis://redis:6379/0"
    CELERY_BROKER_URL: str = "redis://redis:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://redis:6379/2"

    # ── App ──────────────────────────────────────────
    SECRET_KEY: str = "change-me-in-production"
    CORS_ORIGINS: str = "*"

    # ── Context budgets (tokens) ──────────────────────
    ORCHESTRATOR_BUDGET: int = 4000
    DECOMPOSITION_BUDGET: int = 2000
    RETRIEVAL_BUDGET: int = 3000
    CRITIQUE_BUDGET: int = 2000
    SYNTHESIS_BUDGET: int = 3000
    COMPRESSION_BUDGET: int = 1500
    META_BUDGET: int = 2000

    # ── RAG ──────────────────────────────────────────
    RAG_TOP_K: int = 5
    RAG_MULTI_HOP_ROUNDS: int = 2

    # ── Tools ─────────────────────────────────────────
    TOOL_TIMEOUT_SECONDS: int = 30
    TOOL_MAX_RETRIES: int = 2
    CODE_EXEC_TIMEOUT_SECONDS: int = 10


settings = Settings()
