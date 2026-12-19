from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from evalp.batch import BatchManifest, build_batch_requests, collect_batch
from evalp.datasets import Dataset
from evalp.domain import GradeResult, ItemResult, PromptVersion, RunRecord, TargetResponse
from evalp.graders import Grader, TokenF1
from evalp.prompts import PromptRegistry
from evalp.report import render_report, score_chart
from evalp.runner import Runner, RunnerConfig
from evalp.storage import MemoryStore, SqliteStore, load_bundle
from evalp.storage.base import RunStore
from evalp.targets.base import config_hash
from evalp.targets.claude import ClaudeTarget
from tests.conftest import ROOT, _Obj, fake_message


def run_record(run_id: str = "r1", suite: str = "s") -> RunRecord:
    return RunRecord(
        run_id=run_id, suite=suite, dataset_name="d", dataset_hash="h" * 64, split="test", target_type="fake",
        target_config={}, target_config_hash="t", primary_metric="token_f1",
    )


async def _exercise_store(store: RunStore) -> None:
    await store.start()
    run = run_record()
    await store.save_run(run)
    item = ItemResult(
        run_id="r1", item_id="a", response=TargetResponse(text="x"),
        grades={"token_f1": GradeResult(grader="token_f1", score=0.5)},
    )
    await store.save_item(item)
    run.status = "completed"
    await store.save_run(run)  # re-saving the run must NOT drop its items (cascade trap)
    assert [i.item_id for i in await store.get_items("r1")] == ["a"]
    got = await store.get_run("r1")
    assert got is not None and got.status == "completed"
    await store.save_run(run_record("r2", suite="other"))
    assert [r.run_id for r in await store.list_runs("s")] == ["r1"]
    assert len(await store.list_runs()) == 2
    await store.cache_put("k", {"v": 1})
    assert await store.cache_get("k") == {"v": 1} and await store.cache_get("missing") is None
    p = PromptVersion(name="p", version="v1", template="### user\nhi", sha256="abc")
    await store.save_prompt(p)
    await store.save_prompt(p)
    assert await store.list_prompts("p") == [p]
    await store.set_baseline("s", "r1")
    assert await store.get_baseline("s") == "r1" and await store.get_baseline("x") is None
    bundle = await load_bundle(store, "r1")
    assert bundle is not None and len(bundle.items) == 1
    assert await load_bundle(store, "nope") is None
    assert await store.ping()
    await store.close()


async def test_memory_store_contract() -> None:
    await _exercise_store(MemoryStore())


async def test_sqlite_store_contract(tmp_path: Path) -> None:
    await _exercise_store(SqliteStore(str(tmp_path / "x" / "evalp.db")))
    reopened = SqliteStore(str(tmp_path / "x" / "evalp.db"))  # data survives a restart
    assert (await reopened.get_run("r1")) is not None
    await reopened.close()


@pytest.mark.skipif(not os.environ.get("EVALP_TEST_POSTGRES_URL"), reason="set EVALP_TEST_POSTGRES_URL to run")
async def test_postgres_store_contract() -> None:  # pragma: no cover - needs a database
    from evalp.storage.postgres import PostgresStore

    await _exercise_store(PostgresStore(os.environ["EVALP_TEST_POSTGRES_URL"]))


# ---------------------------------------------------------------- report


async def test_report_escapes_untrusted_output_and_labels_fake_data(dataset: Dataset) -> None:
    store = MemoryStore()
    gs: list[Grader] = [TokenF1()]
    runner = Runner(store, RunnerConfig(bootstrap_resamples=200))
    r1 = await runner.run(suite="s", dataset=dataset, split="test", target=_EvilTarget(), graders=gs, primary_metric="token_f1")
    html = render_report("s<script>", [r1])
    assert "<script>alert" not in html and "s&lt;script&gt;" in html
    assert "Demo data" in html and "<svg" in html and r1.run_id in html


def test_score_chart_without_scores() -> None:
    assert "No scored runs" in score_chart([run_record()], "token_f1")


def test_render_report_requires_runs() -> None:
    with pytest.raises(ValueError):
        render_report("s", [])


class _EvilTarget:
    type = "fake"
    model: str | None = "m"
    prompt = None

    def config(self) -> dict[str, Any]:
        return {"evil": True}

    async def invoke(self, item: Any) -> TargetResponse:
        return TargetResponse(text="<script>alert(1)</script>")

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------- batches


class _AsyncIter:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows

    def __aiter__(self) -> _AsyncIter:
        return self

    async def __anext__(self) -> Any:
        if not self.rows:
            raise StopAsyncIteration
        return self.rows.pop(0)


class _FakeBatches:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows

    async def results(self, batch_id: str) -> _AsyncIter:
        return _AsyncIter(list(self.rows))


async def test_batch_requests_and_collect_prefill_the_runner_cache(dataset: Dataset) -> None:
    prompt = PromptRegistry(ROOT / "evals" / "prompts").get("rag_answer@v1")
    target = ClaudeTarget(prompt=prompt, client=object())
    requests, ids = build_batch_requests(target, dataset, "test")
    assert len(requests) == 20 and set(ids.values()) == {i.id for i in dataset.items}
    params = requests[0]["params"]
    assert params["thinking"] == {"type": "adaptive"} and "fallbacks" not in params  # batches reject fallbacks
    assert params["system"][0]["cache_control"] == {"type": "ephemeral"}

    rows = []
    for n, custom_id in enumerate(ids):
        item = next(i for i in dataset.items if i.id == ids[custom_id])
        msg = fake_message(stop_reason="refusal") if n == 0 else fake_message(item.reference or "")
        rows.append(_Obj(custom_id=custom_id, result=_Obj(type="succeeded", message=msg)))
    rows.append(_Obj(custom_id="item-999999", result=_Obj(type="errored")))
    client = _Obj(messages=_Obj(batches=_FakeBatches(rows)))
    manifest = BatchManifest(
        batch_id="b1", dataset_hash=dataset.content_hash, target_config_hash=config_hash(target), custom_ids=ids
    )
    store = MemoryStore()
    counts = await collect_batch(client, manifest, store)
    assert (counts["cached"], counts["refusal"]) == (19, 1)
    assert counts["cost_usd"] == pytest.approx(20 * (100 * 4 + 50 * 20 + 1000 * 0.2) / 1e6 * 0.5)

    # A normal run afterwards is served entirely from cache; the client is never called.
    rec = await Runner(store, RunnerConfig(bootstrap_resamples=200)).run(
        suite="s", dataset=dataset, split="test", target=target, graders=[TokenF1()], primary_metric="token_f1"
    )
    assert rec.totals.cached_items == 20 and rec.totals.refusals == 1
    assert rec.metrics["token_f1"].mean == pytest.approx(19 / 20)
