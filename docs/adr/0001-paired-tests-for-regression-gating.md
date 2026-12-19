# ADR 0001: Gate PRs on paired significance plus a minimum effect size

**Status:** Accepted

## Context
A CI gate that compares raw means ("fail if the score dropped") flaps: on a 30-item
set a single flipped item moves the mean by 3 points. A gate that only checks
statistical significance has the opposite problem on large sets: a 0.3-point drop over
5,000 items is "significant" but not worth blocking a PR.

## Options
1. Threshold on the raw mean difference.
2. Compare two independent bootstrap CIs and fail if they don't overlap.
3. Paired test on per-item differences (paired bootstrap; McNemar for pass/fail), and
   require both `p < alpha` and `delta < -max_drop`.

## Decision
Option 3. Both runs see the same items, so pairing removes per-item difficulty
variance; overlapping-CI checks (option 2) are much less sensitive and are not a test.
The effect-size floor (`max_drop`) is set per suite.

## Consequences
* (+) Gate failures are rare and meaningful; the output explains "not significant at
  this n" instead of silently passing.
* (+) McNemar's b/c counts tell reviewers *how many* items regressed vs got fixed.
* (-) Small eval sets cannot detect moderate regressions; the remedy is more items,
  which the README demonstrates with real output.
* (-) Multiple gated metrics are tested independently (no multiple-comparison
  correction); acceptable for 2-4 metrics, revisit (Holm) if suites gate many.
