"""Async eval runner.

For every item: look up the result cache -> call the target (bounded concurrency,
per-item timeout, retries with exponential backoff + jitter for retryable errors)
-> grade -> persist. Then aggregate each metric with a bootstrap CI.

Design choices (see docs/ARCHITECTURE.md):

* A target *error* or *refusal* scores 0 on every grader: from the user's point
  of view the app failed that item. They are also counted separately so an
  infra outage is never mistaken for a quality regression.
* A grader that cannot grade (missing reference, judge refusal) returns ``None``;
  those items are excluded from that metric and reported as ``n_ungraded``.
* Target responses are cached by (dataset hash, target config hash, item id), so
  re-running after adding a grader costs nothing; judge verdicts are cached by
  (grader config hash, item, output).
"""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import structlog

from evalp.datasets import Dataset
from evalp.domain import (
    EvalItem,
    GradeResult,
    ItemResult,
    MetricSummary,
    RunRecord,
    RunTotals,
    TargetResponse,
    canonical_json,
    sha256_hex,
    utcnow,
)
from evalp.graders import Grader, PointwiseJudgeGrader, grader_hash
from evalp.observability import COST, ITEMS, PRIMARY_SCORE, RETRIES, RUNS, TARGET_LATENCY
from evalp.stats import bootstrap_ci
from evalp.storage.base import RunStore
from evalp.targets.base import Target, TargetError, config_hash

log = structlog.get_logger()


@dataclass(frozen=True)
class RunnerConfig:
    concurrency: int = 8
    max_retries: int = 3
    retry_base_seconds: float = 0.5
    item_timeout_seconds: float = 120.0
    bootstrap_resamples: int = 2000
    seed: int = 1234
    cache_enabled: bool = True


def target_cache_key(dataset_hash: str, target_hash: str, item_id: str) -> str:
    return sha256_hex("target", dataset_hash, target_hash, item_id)


def grade_cache_key(g_hash: str, item: EvalItem, output: str) -> str:
    return sha256_hex("grade", g_hash, canonical_json(item.model_dump(mode="json")), output)


def summarize(results: list[ItemResult], metric: str, *, resamples: int, seed: int) -> MetricSummary:
    grades = [r.grades[metric] for r in results if metric in r.grades]
    scores = [g.score for g in grades if g.score is not None]
    passes = [g.passed for g in grades if g.passed is not None]
    ungraded = len(grades) - len(scores)
    if not scores:
        return MetricSummary(mean=None, ci_low=None, ci_high=None, n=0, n_ungraded=ungraded)
    ci = bootstrap_ci(scores, n_resamples=resamples, seed=seed)
    return MetricSummary(
        mean=ci.estimate,
        ci_low=ci.low,
        ci_high=ci.high,
        n=len(scores),
        n_ungraded=ungraded,
        pass_rate=(sum(passes) / len(passes)) if passes else None,
    )


class Runner:
    def __init__(
        self,
        store: RunStore,
        config: RunnerConfig | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.store = store
        self.config = config or RunnerConfig()
        self._sleep = sleep

    async def run(
        self,
        *,
        suite: str,
        dataset: Dataset,
        split: str | None,
        target: Target,
        graders: list[Grader],
        primary_metric: str,
        judge_info: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        git_sha: str | None = None,
        run_id: str | None = None,
        concurrency: int | None = None,
    ) -> RunRecord:
        items = dataset.split(split)
        if not items:
            raise ValueError(f"split {split!r} of {dataset.version} has no items")
        names = [g.name for g in graders]
        if len(set(names)) != len(names):
            raise ValueError(f"grader names must be unique, got {names}")
        t_hash = config_hash(target)
        params = target.config()
        run = RunRecord(
            run_id=run_id or uuid.uuid4().hex[:16],
            suite=suite,
            dataset_name=dataset.name,
            dataset_hash=dataset.content_hash,
            split=split,
            target_type=target.type,
            target_config=params,
            target_config_hash=t_hash,
            prompt=target.prompt,
            model=target.model,
            params={k: v for k, v in params.items() if k in ("effort", "max_tokens", "temperature")},
            judge=judge_info or {},
            primary_metric=primary_metric,
            graders=names,
            tags=tags or [],
            git_sha=git_sha,
        )
        await self.store.save_run(run)
        if target.prompt is not None:
            await self.store.save_prompt(target.prompt)

        log.info("run_started", run_id=run.run_id, suite=suite, dataset=dataset.version, items=len(items))
        started = time.perf_counter()
        sem = asyncio.Semaphore(concurrency or self.config.concurrency)
        rng = random.Random(self.config.seed)

        async def bounded(item: EvalItem) -> ItemResult:
            async with sem:
                return await self._process(run, dataset.content_hash, t_hash, item, target, graders, rng)

        try:
            results = await asyncio.gather(*(bounded(i) for i in items))
        except BaseException as exc:
            run.status = "failed"
            run.error = repr(exc)
            run.finished_at = utcnow()
            await self.store.save_run(run)
            RUNS.labels(suite, "failed").inc()
            raise

        run.metrics = {
            n: summarize(results, n, resamples=self.config.bootstrap_resamples, seed=self.config.seed) for n in names
        }
        run.totals = self._totals(results, time.perf_counter() - started)
        run.status = "completed"
        run.finished_at = utcnow()
        await self.store.save_run(run)

        RUNS.labels(suite, "completed").inc()
        COST.labels(suite, "target").inc(run.totals.target_cost_usd)
        COST.labels(suite, "judge").inc(run.totals.judge_cost_usd)
        primary = run.metrics.get(primary_metric)
        if primary and primary.mean is not None:
            PRIMARY_SCORE.labels(suite).observe(primary.mean)
        log.info(
            "run_completed",
            run_id=run.run_id,
            primary_metric=primary_metric,
            score=primary.mean if primary else None,
            cost_usd=round(run.totals.total_cost_usd, 6),
        )
        return run

    # ------------------------------------------------------------------ internals

    async def _process(
        self,
        run: RunRecord,
        dataset_hash: str,
        t_hash: str,
        item: EvalItem,
        target: Target,
        graders: list[Grader],
        rng: random.Random,
    ) -> ItemResult:
        key = target_cache_key(dataset_hash, t_hash, item.id)
        cached_value = await self.store.cache_get(key) if self.config.cache_enabled else None
        attempts = 0
        if cached_value is not None:
            response = TargetResponse.model_validate(cached_value)
            cached = True
        else:
            response, attempts = await self._invoke_with_retries(run.suite, item, target, rng)
            cached = False
            if response.outcome != "error" and self.config.cache_enabled:
                await self.store.cache_put(key, response.model_dump(mode="json"))
            TARGET_LATENCY.labels(run.suite).observe(response.latency_ms / 1000)

        grades = await self._grade(item, response, graders)
        result = ItemResult(
            run_id=run.run_id, item_id=item.id, response=response, grades=grades, cached=cached, attempts=attempts
        )
        await self.store.save_item(result)
        ITEMS.labels(run.suite, response.outcome, str(cached).lower()).inc()
        return result

    async def _invoke_with_retries(
        self, suite: str, item: EvalItem, target: Target, rng: random.Random
    ) -> tuple[TargetResponse, int]:
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = await asyncio.wait_for(target.invoke(item), timeout=self.config.item_timeout_seconds)
                return resp, attempt
            except (TargetError, TimeoutError) as exc:
                retryable = isinstance(exc, TimeoutError) or exc.retryable
                message = f"timeout after {self.config.item_timeout_seconds}s" if isinstance(exc, TimeoutError) else str(exc)
                if not retryable or attempt > self.config.max_retries:
                    log.warning("item_failed", item_id=item.id, attempts=attempt, error=message)
                    return TargetResponse(outcome="error", error=message), attempt
                delay = self.config.retry_base_seconds * (2 ** (attempt - 1)) * rng.uniform(0.5, 1.5)
                RETRIES.labels(suite).inc()
                await self._sleep(delay)
            except Exception as exc:  # a buggy adapter must not kill the whole run
                log.exception("item_crashed", item_id=item.id)
                return TargetResponse(outcome="error", error=f"{type(exc).__name__}: {exc}"), attempt

    async def _grade(self, item: EvalItem, response: TargetResponse, graders: list[Grader]) -> dict[str, GradeResult]:
        if response.outcome != "ok":
            return {
                g.name: GradeResult(grader=g.name, score=0.0, passed=False, details={"outcome": response.outcome})
                for g in graders
            }

        async def one(g: Grader) -> GradeResult:
            cacheable = self.config.cache_enabled and isinstance(g, PointwiseJudgeGrader)
            key = grade_cache_key(grader_hash(g), item, response.text) if cacheable else ""
            if cacheable:
                hit = await self.store.cache_get(key)
                if hit is not None:
                    res = GradeResult.model_validate(hit)
                    # Cached verdicts cost nothing this time.
                    return res.model_copy(update={"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0})
            try:
                res = await g.grade(item, response)
            except Exception as exc:
                log.exception("grader_crashed", grader=g.name, item_id=item.id)
                return GradeResult(grader=g.name, score=None, details={"ungraded": f"grader error: {exc}"})
            if cacheable and res.score is not None:
                await self.store.cache_put(key, res.model_dump(mode="json"))
            return res

        results = await asyncio.gather(*(one(g) for g in graders))
        return {r.grader: r for r in results}

    @staticmethod
    def _totals(results: list[ItemResult], wall: float) -> RunTotals:
        t = RunTotals(items=len(results), wall_seconds=round(wall, 3))
        for r in results:
            t.errors += r.response.outcome == "error"
            t.refusals += r.response.outcome == "refusal"
            t.cached_items += r.cached
            t.retries += max(0, r.attempts - 1)
            if not r.cached:
                t.target_input_tokens += r.response.input_tokens + r.response.cache_read_tokens + r.response.cache_write_tokens
                t.target_output_tokens += r.response.output_tokens
                t.target_cost_usd += r.response.cost_usd
            for g in r.grades.values():
                t.judge_input_tokens += g.input_tokens
                t.judge_output_tokens += g.output_tokens
                t.judge_cost_usd += g.cost_usd
        return t
