"""Run-vs-baseline comparison: "is this drop real or noise?"

For each gated metric the candidate is paired with the baseline item-by-item:

* paired bootstrap on the score differences -> delta, CI, p-value
* McNemar on the pass/fail flags (when the grader produces them) -> discordant
  counts b (regressions) / c (fixes) and an exact or chi-square p-value

A metric *regresses* only if the drop is both statistically significant
(p < alpha) and practically meaningful (delta < -max_drop). Requiring both stops
the gate from flapping on noise and from blocking on trivial, significant-only
changes in very large datasets.
"""

from __future__ import annotations

import asyncio
from typing import Literal

from pydantic import BaseModel, Field

from evalp.datasets import Dataset
from evalp.domain import RunBundle
from evalp.judges import Judge, SwappedPairOutcome, pairwise_with_swap
from evalp.stats import bootstrap_ci, mcnemar, paired_bootstrap

Verdict = Literal["regression", "improvement", "no_significant_change", "within_tolerance", "insufficient_data"]


class McNemarSummary(BaseModel):
    regressions: int
    fixes: int
    p_value: float
    method: str


class MetricComparison(BaseModel):
    metric: str
    baseline_mean: float | None
    candidate_mean: float | None
    delta: float | None
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    n_paired: int
    mcnemar: McNemarSummary | None = None
    verdict: Verdict


class ItemDiff(BaseModel):
    item_id: str
    baseline_score: float | None
    candidate_score: float | None
    delta: float | None
    baseline_outcome: str
    candidate_outcome: str
    baseline_text: str
    candidate_text: str


class Comparison(BaseModel):
    baseline_run: str
    candidate_run: str
    suite: str
    alpha: float
    max_drop: float
    metrics: list[MetricComparison]
    item_diffs: list[ItemDiff] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    gate_passed: bool
    reasons: list[str] = Field(default_factory=list)


def compare_runs(
    baseline: RunBundle,
    candidate: RunBundle,
    *,
    metrics: list[str] | None = None,
    alpha: float = 0.05,
    max_drop: float = 0.02,
    min_score: float | None = None,
    resamples: int = 2000,
    seed: int = 0,
    diff_metric: str | None = None,
) -> Comparison:
    b_run, c_run = baseline.run, candidate.run
    metrics = metrics or [c_run.primary_metric]
    warnings: list[str] = []
    if b_run.dataset_hash != c_run.dataset_hash:
        warnings.append(
            f"dataset changed ({b_run.dataset_hash[:12]} -> {c_run.dataset_hash[:12]}); comparing overlapping item ids only"
        )
    if b_run.split != c_run.split:
        warnings.append(f"split differs ({b_run.split} vs {c_run.split})")
    if c_run.totals.errors:
        warnings.append(f"candidate had {c_run.totals.errors} target errors (scored 0) - check infra before blaming quality")
    if c_run.totals.refusals > b_run.totals.refusals:
        warnings.append(f"refusals rose {b_run.totals.refusals} -> {c_run.totals.refusals}")

    b_items = {i.item_id: i for i in baseline.items}
    c_items = {i.item_id: i for i in candidate.items}
    common = sorted(set(b_items) & set(c_items))
    if len(common) < len(c_items):
        warnings.append(f"{len(c_items) - len(common)} candidate items have no baseline counterpart")

    results: list[MetricComparison] = []
    reasons: list[str] = []
    for metric in metrics:
        pairs = [
            (b_items[i].score(metric), c_items[i].score(metric))
            for i in common
        ]
        scored = [(b, c) for b, c in pairs if b is not None and c is not None]
        if not scored:
            results.append(
                MetricComparison(
                    metric=metric, baseline_mean=None, candidate_mean=None, delta=None, ci_low=None,
                    ci_high=None, p_value=None, n_paired=0, verdict="insufficient_data",
                )
            )
            reasons.append(f"{metric}: no paired scores")
            continue
        bs = [b for b, _ in scored]
        cs = [c for _, c in scored]
        test = paired_bootstrap(bs, cs, n_resamples=resamples, alpha=alpha, seed=seed)

        flags = [
            (b_items[i].grades[metric].passed, c_items[i].grades[metric].passed)
            for i in common
            if metric in b_items[i].grades and metric in c_items[i].grades
        ]
        flag_pairs = [(bp, cp) for bp, cp in flags if bp is not None and cp is not None]
        mc = None
        if flag_pairs:
            m = mcnemar([bp for bp, _ in flag_pairs], [cp for _, cp in flag_pairs])
            mc = McNemarSummary(regressions=m.b, fixes=m.c, p_value=m.p_value, method=m.method)

        significant = test.p_value < alpha
        if significant and test.delta < -max_drop:
            verdict: Verdict = "regression"
            reasons.append(
                f"{metric}: dropped {test.delta:+.4f} (95% CI {test.low:+.4f}..{test.high:+.4f}, p={test.p_value:.4f})"
            )
        elif significant and test.delta > max_drop:
            verdict = "improvement"
        elif significant:
            verdict = "within_tolerance"
        else:
            verdict = "no_significant_change"
        c_mean = sum(cs) / len(cs)
        if min_score is not None and metric == c_run.primary_metric and c_mean < min_score:
            reasons.append(f"{metric}: {c_mean:.4f} is below the minimum {min_score}")
        results.append(
            MetricComparison(
                metric=metric,
                baseline_mean=sum(bs) / len(bs),
                candidate_mean=c_mean,
                delta=test.delta,
                ci_low=test.low,
                ci_high=test.high,
                p_value=test.p_value,
                n_paired=test.n,
                mcnemar=mc,
                verdict=verdict,
            )
        )

    dm = diff_metric or c_run.primary_metric
    diffs: list[ItemDiff] = []
    for i in common:
        b, c = b_items[i], c_items[i]
        bsc, csc = b.score(dm), c.score(dm)
        delta = (csc - bsc) if bsc is not None and csc is not None else None
        diffs.append(
            ItemDiff(
                item_id=i,
                baseline_score=bsc,
                candidate_score=csc,
                delta=delta,
                baseline_outcome=b.response.outcome,
                candidate_outcome=c.response.outcome,
                baseline_text=b.response.text[:500],
                candidate_text=c.response.text[:500],
            )
        )
    diffs.sort(key=lambda d: (d.delta if d.delta is not None else 0.0, d.item_id))

    return Comparison(
        baseline_run=b_run.run_id,
        candidate_run=c_run.run_id,
        suite=c_run.suite,
        alpha=alpha,
        max_drop=max_drop,
        metrics=results,
        item_diffs=diffs,
        warnings=warnings,
        gate_passed=not reasons,
        reasons=reasons,
    )


# ---------------------------------------------------------------- pairwise judge


class PairwiseSummary(BaseModel):
    baseline_run: str
    candidate_run: str
    n: int
    candidate_wins: int
    baseline_wins: int
    ties: int
    inconsistent: int
    failed: int
    candidate_win_rate: float | None  # ties count 0.5
    ci_low: float | None
    ci_high: float | None
    judge_cost_usd: float


async def pairwise_compare(
    baseline: RunBundle,
    candidate: RunBundle,
    dataset: Dataset,
    judge: Judge,
    rubric: str,
    *,
    concurrency: int = 8,
    resamples: int = 2000,
    seed: int = 0,
) -> PairwiseSummary:
    """Pairwise LLM-judge comparison with position swapping on every item."""
    by_id = {i.id: i for i in dataset.items}
    b_items = {i.item_id: i for i in baseline.items}
    c_items = {i.item_id: i for i in candidate.items}
    common = sorted(set(b_items) & set(c_items) & set(by_id))
    sem = asyncio.Semaphore(concurrency)

    async def one(item_id: str) -> SwappedPairOutcome:
        async with sem:
            return await pairwise_with_swap(
                judge, rubric, by_id[item_id], b_items[item_id].response.text, c_items[item_id].response.text
            )

    outcomes = await asyncio.gather(*(one(i) for i in common))
    wins = sum(1 for o in outcomes if o.winner == "B")
    losses = sum(1 for o in outcomes if o.winner == "A")
    ties = sum(1 for o in outcomes if o.winner == "tie")
    failed = sum(1 for o in outcomes if o.winner is None)
    inconsistent = sum(1 for o in outcomes if o.winner is not None and not o.consistent)
    values = [1.0 if o.winner == "B" else 0.0 if o.winner == "A" else 0.5 for o in outcomes if o.winner]
    ci = bootstrap_ci(values, n_resamples=resamples, seed=seed) if values else None
    return PairwiseSummary(
        baseline_run=baseline.run.run_id,
        candidate_run=candidate.run.run_id,
        n=len(common),
        candidate_wins=wins,
        baseline_wins=losses,
        ties=ties,
        inconsistent=inconsistent,
        failed=failed,
        candidate_win_rate=ci.estimate if ci else None,
        ci_low=ci.low if ci else None,
        ci_high=ci.high if ci else None,
        judge_cost_usd=sum(o.cost_usd for o in outcomes),
    )
