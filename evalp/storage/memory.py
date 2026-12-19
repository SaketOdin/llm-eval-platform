"""In-memory store for tests and one-off runs."""

from __future__ import annotations

from typing import Any

from evalp.domain import ItemResult, PromptVersion, RunRecord


class MemoryStore:
    def __init__(self) -> None:
        self.runs: dict[str, RunRecord] = {}
        self.items: dict[str, dict[str, ItemResult]] = {}
        self.cache: dict[str, dict[str, Any]] = {}
        self.prompts: dict[tuple[str, str, str], PromptVersion] = {}
        self.baselines: dict[str, str] = {}

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ping(self) -> bool:
        return True

    async def save_run(self, run: RunRecord) -> None:
        self.runs[run.run_id] = run.model_copy(deep=True)

    async def save_item(self, result: ItemResult) -> None:
        self.items.setdefault(result.run_id, {})[result.item_id] = result.model_copy(deep=True)

    async def get_run(self, run_id: str) -> RunRecord | None:
        run = self.runs.get(run_id)
        return run.model_copy(deep=True) if run else None

    async def list_runs(self, suite: str | None = None, limit: int = 50) -> list[RunRecord]:
        runs = [r for r in self.runs.values() if suite is None or r.suite == suite]
        runs.sort(key=lambda r: r.started_at, reverse=True)
        return [r.model_copy(deep=True) for r in runs[:limit]]

    async def get_items(self, run_id: str) -> list[ItemResult]:
        return sorted(self.items.get(run_id, {}).values(), key=lambda i: i.item_id)

    async def cache_get(self, key: str) -> dict[str, Any] | None:
        return self.cache.get(key)

    async def cache_put(self, key: str, value: dict[str, Any]) -> None:
        self.cache[key] = value

    async def save_prompt(self, prompt: PromptVersion) -> None:
        self.prompts[(prompt.name, prompt.version, prompt.sha256)] = prompt

    async def list_prompts(self, name: str | None = None) -> list[PromptVersion]:
        return sorted(
            (p for p in self.prompts.values() if name is None or p.name == name),
            key=lambda p: (p.name, p.version),
        )

    async def set_baseline(self, suite: str, run_id: str) -> None:
        self.baselines[suite] = run_id

    async def get_baseline(self, suite: str) -> str | None:
        return self.baselines.get(suite)
