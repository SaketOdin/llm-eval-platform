"""Statistics checked against hand-computed / textbook values."""

from __future__ import annotations

import math

import pytest

from evalp.stats import (
    bootstrap_ci,
    chi2_sf_1df,
    cohen_kappa,
    mcnemar,
    mean,
    paired_bootstrap,
    percentile,
)


def test_percentile_matches_linear_interpolation() -> None:
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([1, 2, 3, 4], 0.0) == 1
    assert percentile([1, 2, 3, 4], 1.0) == 4
    assert percentile([10, 20, 30, 40, 50], 0.25) == 20


def test_mean_rejects_empty() -> None:
    with pytest.raises(ValueError):
        mean([])


def test_bootstrap_ci_constant_values_has_zero_width() -> None:
    ci = bootstrap_ci([0.7] * 25, n_resamples=500)
    assert (ci.estimate, ci.low, ci.high, ci.n) == (pytest.approx(0.7), pytest.approx(0.7), pytest.approx(0.7), 25)


def test_bootstrap_ci_bernoulli_width_close_to_normal_approximation() -> None:
    values = [1.0, 0.0] * 100  # p = 0.5, n = 200 -> SE = 0.0354, 95% half-width ~ 0.069
    ci = bootstrap_ci(values, n_resamples=4000, seed=1)
    assert ci.low < 0.5 < ci.high
    assert 0.11 < ci.high - ci.low < 0.17


def test_bootstrap_ci_is_deterministic_for_a_seed() -> None:
    values = [0.1, 0.5, 0.9, 0.3, 0.8, 0.2]
    assert bootstrap_ci(values, seed=42) == bootstrap_ci(values, seed=42)


def test_paired_bootstrap_identical_runs_is_not_significant() -> None:
    a = [0.2, 0.9, 0.4, 1.0, 0.0]
    t = paired_bootstrap(a, a)
    assert t.delta == 0 and t.p_value == 1.0


def test_paired_bootstrap_constant_shift_is_exact() -> None:
    t = paired_bootstrap([0.5] * 10, [0.4] * 10)
    assert t.delta == pytest.approx(-0.1)
    assert t.p_value == 0.0


def test_paired_bootstrap_detects_clear_regression() -> None:
    base = [1.0] * 40
    cand = [1.0] * 25 + [0.0] * 15
    t = paired_bootstrap(base, cand, n_resamples=2000, seed=3)
    assert t.delta == pytest.approx(-15 / 40)
    assert t.p_value < 0.01
    assert t.high < 0


def test_paired_bootstrap_single_flip_in_30_is_noise() -> None:
    # One item out of 30 flips: P(item not resampled) + P(resampled >= 2 times) ~ 0.63.
    base = [1.0] * 30
    cand = [1.0] * 29 + [0.0]
    t = paired_bootstrap(base, cand, n_resamples=4000, seed=0)
    assert 0.55 < t.p_value < 0.70


def test_paired_bootstrap_requires_pairs() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap([1.0], [1.0, 0.0])


def test_chi2_sf_known_critical_values() -> None:
    assert chi2_sf_1df(3.841458820694124) == pytest.approx(0.05, abs=1e-9)
    assert chi2_sf_1df(6.634896601021214) == pytest.approx(0.01, abs=1e-9)
    assert chi2_sf_1df(0) == 1.0


def test_mcnemar_exact_binomial() -> None:
    # b = 6 regressions, c = 0 fixes: p = 2 * 0.5**6
    base = [True] * 6 + [True] * 10
    cand = [False] * 6 + [True] * 10
    r = mcnemar(base, cand)
    assert (r.b, r.c, r.method) == (6, 0, "exact_binomial")
    assert r.p_value == pytest.approx(0.03125)


def test_mcnemar_exact_symmetric_is_one() -> None:
    r = mcnemar([True, False, True, False], [False, True, False, True])
    assert r.p_value == pytest.approx(1.0)


def test_mcnemar_chi_square_with_continuity_correction() -> None:
    base = [True] * 25 + [False] * 5
    cand = [False] * 25 + [True] * 5
    r = mcnemar(base, cand)
    assert r.method == "chi2_cc"
    assert r.statistic == pytest.approx((abs(25 - 5) - 1) ** 2 / 30)
    assert r.p_value == pytest.approx(math.erfc(math.sqrt(r.statistic / 2)))
    assert r.p_value == pytest.approx(0.000523, abs=1e-5)


def test_mcnemar_no_discordant_pairs() -> None:
    r = mcnemar([True, False], [True, False])
    assert r.p_value == 1.0


def _expand(yy: int, yn: int, ny: int, nn: int) -> tuple[list[str], list[str]]:
    a = ["y"] * (yy + yn) + ["n"] * (ny + nn)
    b = ["y"] * yy + ["n"] * yn + ["y"] * ny + ["n"] * nn
    return a, b


def test_cohen_kappa_textbook_example_point_four() -> None:
    # 50 items: both yes 20, A yes/B no 5, A no/B yes 10, both no 15 -> kappa 0.4
    a, b = _expand(20, 5, 10, 15)
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_cohen_kappa_second_textbook_example() -> None:
    # 100 items: 45 / 15 / 25 / 15 -> p_o = 0.60, p_e = 0.54, kappa = 0.1304
    a, b = _expand(45, 15, 25, 15)
    assert cohen_kappa(a, b) == pytest.approx(0.06 / 0.46)


def test_cohen_kappa_perfect_and_chance() -> None:
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.0)
    assert cohen_kappa(["p"] * 5, ["p"] * 5) == 1.0
