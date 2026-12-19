"""Typed configuration loaded from environment variables (12-factor)."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="EVALP_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    service_name: str = "llm-eval-platform"

    # --- Storage: "sqlite" is the zero-ops default; "memory" is for tests;
    # "postgres" for a shared, multi-replica deployment.
    store_backend: Literal["memory", "sqlite", "postgres"] = "sqlite"
    sqlite_path: str = "evalp.db"
    database_url: str = "postgresql://evalp:evalp@localhost:5432/evalp"

    # --- Judge (LLM-as-judge). "fake" is a deterministic heuristic for tests/CI.
    judge_provider: Literal["claude", "fake"] = "fake"
    judge_model: str = "claude-opus-5-5"
    judge_effort: Effort = "medium"
    judge_max_tokens: int = 4000

    # --- Claude target defaults (a suite can override model/effort per run)
    target_model: str = "claude-opus-5-5"
    target_effort: Effort = "medium"
    target_max_tokens: int = 16000

    # --- Runner
    concurrency: int = 8
    max_retries: int = 3
    retry_base_seconds: float = 0.5
    item_timeout_seconds: float = 120.0
    bootstrap_resamples: int = 2000
    seed: int = 1234
    cache_enabled: bool = True

    # --- Paths
    suites_dir: str = "evals/suites"
    prompts_dir: str = "evals/prompts"

    # --- API. Comma-separated keys; empty disables auth (local dev only).
    api_keys: str = ""

    def api_key_set(self) -> set[str]:
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
