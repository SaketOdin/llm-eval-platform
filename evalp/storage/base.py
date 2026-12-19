"""Storage port: run history, per-item results, result cache, prompt versions."""

from __future__ import annotations

from typing import Any, Protocol

from evalp.domain import ItemResult, PromptVersion, RunBundle, RunRecord


class RunStore(Protocol):
    async def start(self) -> None: ...

    async def close(self) -> None: ...

    async def ping(self) -> bool: ...

    async def save_run(self, run: RunRecord) -> None:
        """Insert or replace a run record."""
        ...

    async def save_item(self, result: ItemResult) -> None: ...

    async def get_run(self, run_id: str) -> RunRecord | None: ...

    async def list_runs(self, suite: str | None = None, limit: int = 50) -> list[RunRecord]:
        """Newest first."""
        ...

    async def get_items(self, run_id: str) -> list[ItemResult]: ...

    async def cache_get(self, key: str) -> dict[str, Any] | None: ...

    async def cache_put(self, key: str, value: dict[str, Any]) -> None: ...

    async def save_prompt(self, prompt: PromptVersion) -> None: ...

    async def list_prompts(self, name: str | None = None) -> list[PromptVersion]: ...

    async def set_baseline(self, suite: str, run_id: str) -> None: ...

    async def get_baseline(self, suite: str) -> str | None: ...


async def load_bundle(store: RunStore, run_id: str) -> RunBundle | None:
    run = await store.get_run(run_id)
    if run is None:
        return None
    return RunBundle(run=run, items=await store.get_items(run_id))
