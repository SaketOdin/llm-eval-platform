"""Statistics for eval results, implemented with the standard library only.

* ``bootstrap_ci``     - percentile bootstrap CI for a mean score.
* ``paired_bootstrap`` - CI and two-sided p-value for the mean *paired* difference
  between two runs over the same items (the right test for continuous scores).
* ``mcnemar``          - exact/chi-square McNemar test for paired pass/fail outcomes.
* ``cohen_kappa``      - chance-corrected agreement between two raters (judge vs human).

Seeds are explicit so the same inputs always give the same CI (CI gates must be
deterministic).
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return math.fsum(values) / len(values)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (same as numpy's default) of sorted data."""
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo))


@dataclass(frozen=True)
class ConfidenceInterval:
    estimate: float
    low: float
    high: float
    n: int


def bootstrap_ci(
    values: Sequence[float], *, n_resamples: int = 2000, alpha: float = 0.05, seed: int = 0
) -> ConfidenceInterval:
    if not values:
        raise ValueError("bootstrap_ci needs at least one value")
    n = len(values)
    rng = random.Random(seed)
    means = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    return ConfidenceInterval(
        estimate=mean(values),
        low=percentile(means, alpha / 2),
        high=percentile(means, 1 - alpha / 2),
        n=n,
    )


@dataclass(frozen=True)
class PairedTest:
    delta: float  # mean(candidate - baseline)
    low: float
    high: float
    p_value: float
    n: int
    method: str


def paired_bootstrap(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedTest:
    """Resample *items* (keeping each pair together) and look at the distribution
    of the mean difference. Pairing removes per-item difficulty variance, so it is
    far more sensitive than comparing two independent CIs.

    The two-sided p-value uses the bootstrap distribution shifted to the null
    (mean difference zero): p = P(|d* - d| >= |d|)."""
    if len(baseline) != len(candidate):
        raise ValueError("paired test needs equal-length sequences")
    if not baseline:
        raise ValueError("paired test needs at least one pair")
    diffs = [c - b for b, c in zip(baseline, candidate, strict=True)]
    n = len(diffs)
    observed = mean(diffs)
    if all(d == diffs[0] for d in diffs):
        # Zero variance: the difference is exact, not sampled.
        p = 1.0 if observed == 0 else 0.0
        return PairedTest(observed, observed, observed, p, n, "paired_bootstrap")
    rng = random.Random(seed)
    boots = sorted(math.fsum(rng.choices(diffs, k=n)) / n for _ in range(n_resamples))
    extreme = sum(1 for d in boots if abs(d - observed) >= abs(observed))
    # +1 smoothing: a bootstrap p-value can never be exactly 0 with finite resamples.
    p = (extreme + 1) / (n_resamples + 1)
    return PairedTest(
        delta=observed,
        low=percentile(boots, alpha / 2),
        high=percentile(boots, 1 - alpha / 2),
        p_value=min(1.0, p),
        n=n,
        method="paired_bootstrap",
    )


def chi2_sf_1df(x: float) -> float:
    """Survival function of the chi-square distribution with 1 degree of freedom."""
    if x <= 0:
        return 1.0
    return math.erfc(math.sqrt(x / 2.0))


@dataclass(frozen=True)
class McNemarResult:
    b: int  # baseline pass, candidate fail  (regressions)
    c: int  # baseline fail, candidate pass  (fixes)
    statistic: float
    p_value: float
    method: str


def mcnemar(
    baseline_pass: Sequence[bool], candidate_pass: Sequence[bool], *, exact_threshold: int = 25
) -> McNemarResult:
    """McNemar's test on the discordant pairs. Uses the exact binomial test when
    b + c < ``exact_threshold`` (the chi-square approximation is poor there),
    otherwise chi-square with Edwards' continuity correction."""
    if len(baseline_pass) != len(candidate_pass):
        raise ValueError("mcnemar needs equal-length sequences")
    b = sum(1 for x, y in zip(baseline_pass, candidate_pass, strict=True) if x and not y)
    c = sum(1 for x, y in zip(baseline_pass, candidate_pass, strict=True) if y and not x)
    n = b + c
    if n == 0:
        return McNemarResult(b, c, 0.0, 1.0, "none")
    if n < exact_threshold:
        k = min(b, c)
        tail = math.fsum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
        return McNemarResult(b, c, float(k), min(1.0, 2.0 * tail), "exact_binomial")
    stat = (abs(b - c) - 1.0) ** 2 / n
    return McNemarResult(b, c, stat, chi2_sf_1df(stat), "chi2_cc")


def cohen_kappa(rater_a: Sequence[Hashable], rater_b: Sequence[Hashable]) -> float:
    """Cohen's kappa: (p_o - p_e) / (1 - p_e). 1 = perfect, 0 = chance-level."""
    if len(rater_a) != len(rater_b):
        raise ValueError("raters must label the same items")
    if not rater_a:
        raise ValueError("cohen_kappa needs at least one item")
    n = len(rater_a)
    observed = sum(1 for x, y in zip(rater_a, rater_b, strict=True) if x == y) / n
    count_a, count_b = Counter(rater_a), Counter(rater_b)
    expected = sum(count_a[k] * count_b.get(k, 0) for k in count_a) / (n * n)
    if expected == 1.0:
        # Both raters used one identical label for everything: agreement is total
        # but carries no information; by convention report 1.0 if they agree.
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)
