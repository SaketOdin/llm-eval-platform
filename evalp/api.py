"""HTTP API: start runs, fetch results, compare runs, render reports.

Security model: runs can only be started from suites already on disk in
``EVALP_SUITES_DIR`` (no arbitrary paths, no inline suites), and request-time
overrides are limited to an allowlist so an API caller cannot point an HTTP target
at an arbitrary URL (SSRF) or swap the dataset.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from pathlib import Path
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from evalp.compare import Comparison
from evalp.container import Container
from evalp.domain import ItemResult, PromptVersion, RunRecord
from evalp.report import render_report
from evalp.suite import SuiteSpec, load_suite

log = structlog.get_logger()
router = APIRouter(prefix="/v1")

ALLOWED_OVERRIDES = {
    "split",
    "concurrency",
    "target.model",
    "target.effort",
    "target.max_tokens",
    "target.prompt",
    "target.degrade",
    "target.seed",
}
_SUITE_NAME = re.compile(r"^[A-Za-z0-9_\-]+$")


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


async def require_api_key(
    request: Request, x_api_key: Annotated[str | None, Header()] = None
) -> None:
    keys = request.app.state.container.settings.api_key_set()
    if keys and x_api_key not in keys:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing X-API-Key")


Auth = Depends(require_api_key)


class StartRunRequest(BaseModel):
    suite: str = Field(description="Suite file name in EVALP_SUITES_DIR, without .toml")
    overrides: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list, max_length=10)


class StartRunResponse(BaseModel):
    run_id: str
    status: str
    suite: str


def resolve_suite(container: Container, name: str, overrides: dict[str, Any] | None = None) -> SuiteSpec:
    if not _SUITE_NAME.match(name):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "invalid suite name")
    path = Path(container.settings.suites_dir) / f"{name}.toml"
    if not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"suite {name!r} not found")
    overrides = overrides or {}
    bad = sorted(set(overrides) - ALLOWED_OVERRIDES)
    if bad:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"overrides not allowed via API: {bad}")
    try:
        return load_suite(path, [f"{k}={json.dumps(v)}" for k, v in overrides.items()])
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


def _scan_suites(suites_dir: str) -> list[dict[str, str]]:
    out = []
    for p in sorted(Path(suites_dir).glob("*.toml")):
        try:
            s = load_suite(p)
            out.append({"suite": p.stem, "name": s.name, "description": s.description, "primary_metric": s.primary_metric})
        except Exception as exc:  # a broken suite file should not break the listing
            out.append({"suite": p.stem, "error": str(exc)})
    return out


@router.get("/suites", dependencies=[Auth])
async def list_suites(container: ContainerDep) -> list[dict[str, str]]:
    return await asyncio.to_thread(_scan_suites, container.settings.suites_dir)


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED, dependencies=[Auth])
async def start_run(request: Request, container: ContainerDep, body: StartRunRequest) -> StartRunResponse:
    suite = resolve_suite(container, body.suite, body.overrides)
    run_id = uuid.uuid4().hex[:16]
    tasks: set[asyncio.Task[Any]] = request.app.state.tasks

    async def work() -> None:
        try:
            await container.service.run_suite(suite, tags=[*body.tags, "api"], run_id=run_id)
        except Exception:
            log.exception("api_run_failed", run_id=run_id, suite=suite.name)

    task = asyncio.create_task(work())
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return StartRunResponse(run_id=run_id, status="running", suite=suite.name)


@router.get("/runs", dependencies=[Auth])
async def list_runs(
    container: ContainerDep, suite: str | None = None, limit: Annotated[int, Query(ge=1, le=500)] = 50
) -> list[RunRecord]:
    return await container.store.list_runs(suite, limit=limit)


async def _run_or_404(container: Container, run_id: str) -> RunRecord:
    run = await container.store.get_run(run_id)
    if run is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "run not found")
    return run


@router.get("/runs/{run_id}", dependencies=[Auth])
async def get_run(container: ContainerDep, run_id: str) -> RunRecord:
    return await _run_or_404(container, run_id)


@router.get("/runs/{run_id}/items", dependencies=[Auth])
async def get_items(container: ContainerDep, run_id: str) -> list[ItemResult]:
    await _run_or_404(container, run_id)
    return await container.store.get_items(run_id)


@router.get("/compare", dependencies=[Auth])
async def compare(
    container: ContainerDep, baseline: str, candidate: str, suite: str | None = None
) -> Comparison:
    for rid in (baseline, candidate):
        run = await _run_or_404(container, rid)
        if run.status != "completed":
            raise HTTPException(status.HTTP_409_CONFLICT, f"run {rid} is {run.status}")
    spec = resolve_suite(container, suite) if suite else None
    return container.service.compare(
        await container.service.bundle(baseline), await container.service.bundle(candidate), spec
    )


@router.get("/runs/{run_id}/report", response_class=HTMLResponse, dependencies=[Auth])
async def run_report(container: ContainerDep, run_id: str, limit: Annotated[int, Query(ge=1, le=200)] = 30) -> str:
    run = await _run_or_404(container, run_id)
    history = [
        r
        for r in reversed(await container.store.list_runs(run.suite, limit=limit))
        if r.status == "completed" and r.started_at <= run.started_at
    ]
    if not history:
        raise HTTPException(status.HTTP_409_CONFLICT, "run has not completed")
    cmp = None
    base_id = await container.store.get_baseline(run.suite)
    if base_id is None and len(history) >= 2:
        base_id = history[-2].run_id
    if base_id and base_id != history[-1].run_id:
        cmp = container.service.compare(
            await container.service.bundle(base_id), await container.service.bundle(history[-1].run_id)
        )
    return render_report(run.suite, history, comparison=cmp)


@router.put("/suites/{suite}/baseline/{run_id}", dependencies=[Auth])
async def set_baseline(container: ContainerDep, suite: str, run_id: str) -> dict[str, str]:
    run = await _run_or_404(container, run_id)
    if run.suite != suite:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "run belongs to a different suite")
    await container.store.set_baseline(suite, run_id)
    return {"suite": suite, "baseline": run_id}


@router.get("/prompts", dependencies=[Auth])
async def list_prompts(container: ContainerDep, name: str | None = None) -> list[PromptVersion]:
    return await container.store.list_prompts(name)
