"""PostgreSQL store (optional): shared run history for multiple API replicas and
scheduled CronJob runs. Same logical schema as SQLite, with JSONB payloads
(see migrations/001_init.sql)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evalp.domain import ItemResult, PromptVersion, RunRecord

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"


class PostgresStore:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._pool: Any = None

    @property
    def pool(self) -> Any:
        if self._pool is None:
            raise RuntimeError("PostgresStore.start() has not been called")
        return self._pool

    async def start(self) -> None:
        import asyncpg

        self._pool = await asyncpg.create_pool(self.dsn, min_size=1, max_size=10)
        sql = (MIGRATIONS / "001_init.sql").read_text(encoding="utf-8")
        async with self.pool.acquire() as conn:
            await conn.execute(sql)

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def ping(self) -> bool:
        try:
            async with self.pool.acquire() as conn:
                return bool(await conn.fetchval("SELECT 1") == 1)
        except Exception:
            return False

    async def save_run(self, run: RunRecord) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO runs (run_id, suite, status, started_at, data) VALUES ($1, $2, $3, $4, $5::jsonb)
                   ON CONFLICT (run_id) DO UPDATE SET status = EXCLUDED.status, data = EXCLUDED.data""",
                run.run_id, run.suite, run.status, run.started_at, run.model_dump_json(),
            )

    async def save_item(self, result: ItemResult) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO item_results (run_id, item_id, data) VALUES ($1, $2, $3::jsonb)
                   ON CONFLICT (run_id, item_id) DO UPDATE SET data = EXCLUDED.data""",
                result.run_id, result.item_id, result.model_dump_json(),
            )

    async def get_run(self, run_id: str) -> RunRecord | None:
        async with self.pool.acquire() as conn:
            data = await conn.fetchval("SELECT data::text FROM runs WHERE run_id = $1", run_id)
        return RunRecord.model_validate_json(data) if data else None

    async def list_runs(self, suite: str | None = None, limit: int = 50) -> list[RunRecord]:
        async with self.pool.acquire() as conn:
            if suite is None:
                rows = await conn.fetch("SELECT data::text AS d FROM runs ORDER BY started_at DESC LIMIT $1", limit)
            else:
                rows = await conn.fetch(
                    "SELECT data::text AS d FROM runs WHERE suite = $1 ORDER BY started_at DESC LIMIT $2", suite, limit
                )
        return [RunRecord.model_validate_json(r["d"]) for r in rows]

    async def get_items(self, run_id: str) -> list[ItemResult]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT data::text AS d FROM item_results WHERE run_id = $1 ORDER BY item_id", run_id
            )
        return [ItemResult.model_validate_json(r["d"]) for r in rows]

    async def cache_get(self, key: str) -> dict[str, Any] | None:
        async with self.pool.acquire() as conn:
            raw = await conn.fetchval("SELECT value::text FROM result_cache WHERE key = $1", key)
        if raw is None:
            return None
        value: dict[str, Any] = json.loads(raw)
        return value

    async def cache_put(self, key: str, value: dict[str, Any]) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO result_cache (key, value) VALUES ($1, $2::jsonb)
                   ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, created_at = now()""",
                key, json.dumps(value),
            )

    async def save_prompt(self, prompt: PromptVersion) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO prompts (name, version, sha256, template) VALUES ($1, $2, $3, $4)
                   ON CONFLICT DO NOTHING""",
                prompt.name, prompt.version, prompt.sha256, prompt.template,
            )

    async def list_prompts(self, name: str | None = None) -> list[PromptVersion]:
        async with self.pool.acquire() as conn:
            if name is None:
                rows = await conn.fetch("SELECT name, version, template, sha256 FROM prompts ORDER BY name, version")
            else:
                rows = await conn.fetch(
                    "SELECT name, version, template, sha256 FROM prompts WHERE name = $1 ORDER BY version", name
                )
        return [PromptVersion(**dict(r)) for r in rows]

    async def set_baseline(self, suite: str, run_id: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO baselines (suite, run_id) VALUES ($1, $2)
                   ON CONFLICT (suite) DO UPDATE SET run_id = EXCLUDED.run_id""",
                suite, run_id,
            )

    async def get_baseline(self, suite: str) -> str | None:
        async with self.pool.acquire() as conn:
            value = await conn.fetchval("SELECT run_id FROM baselines WHERE suite = $1", suite)
        return str(value) if value is not None else None
