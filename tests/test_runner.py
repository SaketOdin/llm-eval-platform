"""Runner behaviour with the fake target and the fake judge."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from evalp.datasets import Dataset
from evalp.domain import EvalItem, TargetResponse
from evalp.graders import Contains, Grader, HitAtK, PointwiseJudgeGrader, TokenF1
from evalp.judges import FakeJudge
from evalp.runner import Runner, RunnerConfig
from evalp.storage.memory import MemoryStore
from evalp.targets import FakeTarget, TargetError


def graders(judge: FakeJudge | None = None) -> list[Grader]:
    return [TokenF1(), Contains(), HitAtK(k=1), PointwiseJudgeGrader(judge=judge or FakeJudge(), rubric="r")]


class Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, d: float) -> None:
        self.delays.append(d)


def runner(store: MemoryStore, sleep: Sleeps | None = None, **cfg: Any) -> Runner:
    config = RunnerConfig(**{"bootstrap_resamples": 300, "retry_base_seconds": 0.1, **cfg})
    return Runner(store, config, sleep=sleep or Sleeps())


async def run(r: Runner, dataset: Dataset, target: Any, gs: list[Grader] | None = None, **kw: Any):  # type: ignore[no-untyped-def]
    return await r.run(
        suite="unit", dataset=dataset, split="test", target=target, graders=gs or graders(), primary_metric="token_f1", **kw
    )


async def test_perfect_run_scores_and_persists(dataset: Dataset) -> None:
    store = MemoryStore()
    rec = await run(runner(store), dataset, FakeTarget())
    assert rec.status == "completed" and rec.totals.items == 20
    for name in ("token_f1", "contains", "hit@1", "judge"):
        m = rec.metrics[name]
        assert m.mean == 1.0 and m.n == 20 and m.ci_low == 1.0
    assert len(await store.get_items(rec.run_id)) == 20
    stored = await store.get_run(rec.run_id)
    assert stored is not None and stored.dataset_hash == dataset.content_hash and stored.target_config_hash


async def test_degraded_run_has_lower_score_and_ci(dataset: Dataset) -> None:
    rec = await run(runner(MemoryStore()), dataset, FakeTarget(degrade=0.5, seed=3))
    m = rec.metrics["token_f1"]
    assert m.mean is not None and m.ci_low is not None and m.ci_high is not None
    assert 0 < m.mean < 1 and m.ci_low <= m.mean <= m.ci_high


async def test_retries_with_exponential_backoff(dataset: Dataset) -> None:
    sleeps = Sleeps()
    target = FakeTarget(fail_first=2)
    rec = await run(runner(MemoryStore(), sleeps, max_retries=3, concurrency=1), dataset, target)
    assert rec.totals.errors == 0 and rec.totals.retries == 40  # 2 retries x 20 items
    first_item = sleeps.delays[:2]
    assert 0.05 <= first_item[0] <= 0.15 and 0.1 <= first_item[1] <= 0.3  # base * 2**n * jitter[0.5, 1.5]


async def test_exhausted_retries_become_error_items_scored_zero(dataset: Dataset) -> None:
    rec = await run(runner(MemoryStore(), max_retries=1), dataset, FakeTarget(fail_first=5))
    assert rec.totals.errors == 20 and rec.metrics["token_f1"].mean == 0.0
    assert rec.totals.retries == 20  # one retry each, then give up


async def test_non_retryable_error_is_not_retried(dataset: Dataset) -> None:
    class Fatal(FakeTarget):
        async def invoke(self, item: EvalItem) -> TargetResponse:
            self.calls[item.id] += 1
            raise TargetError("bad request", retryable=False)

    t = Fatal()
    store = MemoryStore()
    rec = await run(runner(store), dataset, t)
    assert rec.totals.errors == 20 and all(n == 1 for n in t.calls.values())
    item = (await store.get_items(rec.run_id))[0]
    assert item.response.error == "bad request" and item.grades["token_f1"].details["outcome"] == "error"


async def test_crashing_adapter_does_not_kill_the_run(dataset: Dataset) -> None:
    class Buggy(FakeTarget):
        async def invoke(self, item: EvalItem) -> TargetResponse:
            raise KeyError("oops")

    rec = await run(runner(MemoryStore()), dataset, Buggy())
    assert rec.status == "completed" and rec.totals.errors == 20


async def test_timeout_is_retryable(dataset: Dataset) -> None:
    class Slow(FakeTarget):
        async def invoke(self, item: EvalItem) -> TargetResponse:
            self.calls[item.id] += 1
            if self.calls[item.id] == 1:
                await asyncio.sleep(1)
            return await super().invoke(item)

    rec = await run(runner(MemoryStore(), item_timeout_seconds=0.02), dataset, Slow())
    assert rec.totals.errors == 0 and rec.totals.retries == 20


async def test_refusals_are_counted_separately(dataset: Dataset) -> None:
    items = [i.model_copy(update={"tags": ["unsafe"]}) if n < 5 else i for n, i in enumerate(dataset.items)]
    ds = Dataset(name="r", items=tuple(items), content_hash="h")
    rec = await run(runner(MemoryStore()), ds, FakeTarget(refuse_tag="unsafe"))
    assert rec.totals.refusals == 5 and rec.totals.errors == 0
    assert rec.metrics["token_f1"].mean == pytest.approx(15 / 20)


async def test_concurrency_limit_is_respected(dataset: Dataset) -> None:
    class Tracking(FakeTarget):
        in_flight = 0
        peak = 0

        async def invoke(self, item: EvalItem) -> TargetResponse:
            Tracking.in_flight += 1
            Tracking.peak = max(Tracking.peak, Tracking.in_flight)
            await asyncio.sleep(0.005)
            Tracking.in_flight -= 1
            return await super().invoke(item)

    await run(runner(MemoryStore(), concurrency=3), dataset, Tracking())
    assert Tracking.peak == 3


async def test_result_cache_by_dataset_target_and_item(dataset: Dataset) -> None:
    store = MemoryStore()
    r = runner(store)
    t1 = FakeTarget(seed=1)
    first = await run(r, dataset, t1)
    assert first.totals.cached_items == 0
    t2 = FakeTarget(seed=1)  # same config, fresh instance
    second = await run(r, dataset, t2)
    assert second.totals.cached_items == 20 and sum(t2.calls.values()) == 0
    assert second.metrics["token_f1"].mean == first.metrics["token_f1"].mean
    t3 = FakeTarget(seed=2)  # config change -> cache miss
    third = await run(r, dataset, t3)
    assert third.totals.cached_items == 0 and sum(t3.calls.values()) == 20


async def test_cache_can_be_disabled(dataset: Dataset) -> None:
    store = MemoryStore()
    await run(runner(store, cache_enabled=False), dataset, FakeTarget())
    t = FakeTarget()
    rec = await run(runner(store, cache_enabled=False), dataset, t)
    assert rec.totals.cached_items == 0 and sum(t.calls.values()) == 20 and store.cache == {}


async def test_errors_are_not_cached(dataset: Dataset) -> None:
    store = MemoryStore()
    await run(runner(store, max_retries=0), dataset, FakeTarget(fail_first=1))
    t = FakeTarget()
    rec = await run(runner(store), dataset, t)
    assert rec.totals.cached_items == 0 and rec.totals.errors == 0


async def test_judge_verdicts_are_cached(dataset: Dataset) -> None:
    store = MemoryStore()
    judge = FakeJudge()
    gs: list[Grader] = [PointwiseJudgeGrader(judge=judge, rubric="r"), TokenF1()]
    await run(runner(store), dataset, FakeTarget(), gs)
    assert judge.calls == 20
    await run(runner(store, cache_enabled=True), dataset, FakeTarget(seed=99), gs)  # new target, same outputs
    assert judge.calls == 20
    await run(runner(store), dataset, FakeTarget(), [PointwiseJudgeGrader(judge=judge, rubric="other"), TokenF1()])
    assert judge.calls == 40  # rubric change invalidates


async def test_cost_and_token_accounting(dataset: Dataset) -> None:
    class Priced(FakeTarget):
        async def invoke(self, item: EvalItem) -> TargetResponse:
            r = await super().invoke(item)
            return r.model_copy(update={"input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001})

    rec = await run(runner(MemoryStore()), dataset, Priced())
    assert rec.totals.target_input_tokens == 200 and rec.totals.target_output_tokens == 100
    assert rec.totals.target_cost_usd == pytest.approx(0.02)


async def test_grader_exception_is_ungraded(dataset: Dataset) -> None:
    class Boom(TokenF1):
        async def grade(self, item, response):  # type: ignore[no-untyped-def]
            raise RuntimeError("bad grader")

    rec = await run(runner(MemoryStore()), dataset, FakeTarget(), [Boom(name="boom"), TokenF1()])
    assert rec.metrics["boom"].n == 0 and rec.metrics["boom"].n_ungraded == 20


async def test_validation_errors(dataset: Dataset) -> None:
    with pytest.raises(ValueError, match="unique"):
        await run(runner(MemoryStore()), dataset, FakeTarget(), [TokenF1(), TokenF1()])
    r = runner(MemoryStore())
    with pytest.raises(ValueError, match="no items"):
        await r.run(suite="u", dataset=dataset, split="nope", target=FakeTarget(), graders=graders(), primary_metric="token_f1")
