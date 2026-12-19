# ADR 0002: LLM-as-judge with structured output, position swap and calibration

**Status:** Accepted

## Context
Reference metrics (F1, exact match) miss paraphrases and reward word overlap; humans
don't scale. LLM judges scale but have known failure modes: unparseable output,
position bias in pairwise comparisons, verbosity bias, and unknown agreement with
human judgement.

## Decision
* **Structured output.** The judge is constrained with `output_config.format` (JSON
  schema with `reasoning` before `score`/`winner`) and validated with pydantic, which
  also enforces constraints the schema doesn't (score 1-5). Invalid output is
  *ungraded*, never coerced to a number.
* **Position swap.** Every pairwise comparison is run in both orders; disagreement
  becomes a tie and is counted as inconsistent, which directly measures position bias.
* **Rubrics in the system prompt, cached.** One stable cached prefix per rubric; only the
  item goes in the user turn, with candidate outputs escaped inside XML tags and marked
  as data (outputs may contain prompt injections aimed at the judge).
* **Calibration before gating.** `evalp calibrate` reports raw agreement, Cohen's kappa
  and the confusion matrix against a human-labelled set; the docs recommend kappa >= 0.6
  before a judge metric gates a PR.
* **Separate judge config.** The judge's model and effort are configured independently
  of the target's, so the judge doesn't change when the target model does.

## Consequences
* (+) Judge scores are reproducible inputs to the same statistics as other metrics.
* (+) Judge verdicts are cached by (grader config, item, output): re-running a suite
  with an unchanged output costs nothing.
* (-) Position swap doubles pairwise cost. Accepted: pairwise is used for decisions
  between two candidates, not on every CI run.
* (-) The bundled labelled set (24 items) is illustrative and was written by the
  author; a real deployment needs labels from domain experts and more of them.
