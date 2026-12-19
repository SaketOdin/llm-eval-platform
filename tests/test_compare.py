from __future__ import annotations

import pytest

from evalp.calibration import calibrate, load_labels
from evalp.compare import compare_runs, pairwise_compare
from evalp.datasets import Dataset, dataset_from_items
from evalp.domain import RunBundle
from evalp.graders import Grader, HitAtK, TokenF1
from evalp.judges import FakeJudge
from evalp.runner import Runner, RunnerConfig
from evalp.storage import MemoryStore, load_bundle
from evalp.targets import FakeTarget
from tests.conftest import ROOT, make_items


async def bundle(dataset: Dataset, target: FakeTarget, store: MemoryStore | None = None) -> RunBundle:
    store = store or MemoryStore()
    gs: list[Grader] = [TokenF1(), HitAtK(k=1)]
    rec = await Runner(store, RunnerConfig(bootstrap_resamples=300, cache_enabled=False)).run(
        suite="unit", dataset=dataset, split="test", target=target, graders=gs, primary_metric="token_f1"
    )
    b = await load_bundle(store, rec.run_id)
    assert b is not None
    return b


@pytest.fixture
def big() -> Dataset:
    return dataset_from_items("big", make_items(120))


async def test_identical_runs_pass(big: Dataset) -> None:
    a = await bundle(big, FakeTarget(seed=1))
    b = await bundle(big, FakeTarget(seed=1))
    cmp = compare_runs(a, b, metrics=["token_f1", "hit@1"])
    assert cmp.gate_passed and all(m.verdict == "no_significant_change" for m in cmp.metrics)
    assert all(d.delta == 0 for d in cmp.item_diffs)


async def test_large_degradation_is_a_significant_regression(big: Dataset) -> None:
    base = await bundle(big, FakeTarget(seed=1))
    cand = await bundle(big, FakeTarget(seed=1, degrade=0.3))
    cmp = compare_runs(base, cand, metrics=["token_f1", "hit@1"], resamples=1000)
    assert not cmp.gate_passed
    m = cmp.metrics[0]
    assert m.verdict == "regression" and m.delta is not None and m.delta < -0.15
    assert m.p_value is not None and m.p_value < 0.01
    assert m.mcnemar is not None and m.mcnemar.fixes == 0 and m.mcnemar.regressions > 20
    assert cmp.item_diffs[0].delta == -1.0  # worst first
    assert "token_f1: dropped" in cmp.reasons[0]


async def test_improvement_is_not_a_failure(big: Dataset) -> None:
    base = await bundle(big, FakeTarget(seed=1, degrade=0.3))
    cand = await bundle(big, FakeTarget(seed=1))
    cmp = compare_runs(base, cand)
    assert cmp.gate_passed and cmp.metrics[0].verdict == "improvement"


async def test_tiny_drop_is_noise_on_small_sets() -> None:
    small = dataset_from_items("small", make_items(30))
    base = await bundle(small, FakeTarget(seed=7))
    # Degrade exactly one item by hand.
    cand = base.model_copy(deep=True)
    victim = cand.items[0]
    victim.grades["token_f1"] = victim.grades["token_f1"].model_copy(update={"score": 0.0, "passed": False})
    cand.run.run_id = "cand"
    cmp = compare_runs(base, cand, resamples=2000)
    assert cmp.gate_passed and cmp.metrics[0].verdict == "no_significant_change"
    assert cmp.metrics[0].p_value is not None and cmp.metrics[0].p_value > 0.3


async def test_significant_but_small_drop_is_within_tolerance(big: Dataset) -> None:
    base = await bundle(big, FakeTarget(seed=1))
    cand = base.model_copy(deep=True)
    cand.run.run_id = "cand"
    for it in cand.items:  # every item loses exactly 0.01: significant, but below max_drop=0.02
        g = it.grades["token_f1"]
        it.grades["token_f1"] = g.model_copy(update={"score": (g.score or 0) - 0.01})
    cmp = compare_runs(base, cand, max_drop=0.02)
    assert cmp.gate_passed and cmp.metrics[0].verdict == "within_tolerance"


async def test_min_score_and_warnings(big: Dataset) -> None:
    base = await bundle(big, FakeTarget(seed=1, degrade=0.5))
    other = dataset_from_items("other", make_items(100))
    cand = await bundle(other, FakeTarget(seed=1, degrade=0.5))
    cmp = compare_runs(base, cand, min_score=0.9)
    assert not cmp.gate_passed
    assert any("below the minimum" in r for r in cmp.reasons)
    assert any("dataset changed" in w for w in cmp.warnings)


async def test_missing_metric_is_insufficient_data(big: Dataset) -> None:
    a = await bundle(big, FakeTarget())
    cmp = compare_runs(a, a, metrics=["nope"])
    assert cmp.metrics[0].verdict == "insufficient_data" and not cmp.gate_passed


async def test_pairwise_compare_with_position_swap(big: Dataset) -> None:
    base = await bundle(big, FakeTarget(seed=1, degrade=0.4))
    cand = await bundle(big, FakeTarget(seed=1))
    s = await pairwise_compare(base, cand, big, FakeJudge(), "rubric", resamples=300)
    assert s.n == 120 and s.candidate_wins > 30 and s.baseline_wins == 0 and s.inconsistent == 0
    assert s.candidate_win_rate is not None and s.candidate_win_rate > 0.5
    biased = await pairwise_compare(base, cand, big, FakeJudge(position_bias="first"), "rubric", resamples=300)
    assert biased.inconsistent == 120 and biased.ties == 120 and biased.candidate_win_rate == 0.5


async def test_calibration_kappa_on_repo_labels() -> None:
    labels = load_labels(ROOT / "evals" / "datasets" / "judge_labels.jsonl")
    report = await calibrate(FakeJudge(), "rubric", labels)
    assert report.n == len(labels) == 24 and report.n_failed == 0
    tp, fp, fn, tn = (report.confusion[k] for k in ("tp", "fp", "fn", "tn"))
    assert tp + fp + fn + tn == 24
    # kappa recomputed from the confusion matrix must match.
    n = 24
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
    assert report.kappa == pytest.approx((po - pe) / (1 - pe))
