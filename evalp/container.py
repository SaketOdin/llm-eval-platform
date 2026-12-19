"""Composition root: builds concrete adapters from settings (dependency injection)."""

from __future__ import annotations

from dataclasses import dataclass

from evalp.config import Settings
from evalp.judges import Judge
from evalp.prompts import PromptRegistry
from evalp.services import EvalService, TargetFactory, build_judge
from evalp.storage.base import RunStore
from evalp.storage.memory import MemoryStore
from evalp.storage.sqlite import SqliteStore
from evalp.targets import build_target


@dataclass
class Container:
    settings: Settings
    store: RunStore
    judge: Judge
    prompts: PromptRegistry
    service: EvalService

    async def start(self) -> None:
        await self.store.start()

    async def close(self) -> None:
        await self.store.close()


def build_store(settings: Settings) -> RunStore:
    if settings.store_backend == "memory":
        return MemoryStore()
    if settings.store_backend == "postgres":
        from evalp.storage.postgres import PostgresStore

        return PostgresStore(settings.database_url)
    return SqliteStore(settings.sqlite_path)


def build_container(
    settings: Settings,
    *,
    store: RunStore | None = None,
    judge: Judge | None = None,
    target_factory: TargetFactory = build_target,
) -> Container:
    store = store or build_store(settings)
    judge = judge or build_judge({}, settings)
    prompts = PromptRegistry(settings.prompts_dir)
    service = EvalService(settings, store, judge, prompts, target_factory=target_factory)
    return Container(settings=settings, store=store, judge=judge, prompts=prompts, service=service)
