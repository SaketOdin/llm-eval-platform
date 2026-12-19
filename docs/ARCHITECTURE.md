# Architecture

## 1. Problem

LLM applications change constantly: prompts, models, effort settings, retrieval
parameters, the documents behind a RAG index. Each change can silently improve one
thing and break another, and LLM outputs are noisy enough that "the score went from
0.84 to 0.81" means nothing on its own. The platform answers three questions:

1. **How good is it?** A score per metric, with a confidence interval.
2. **Did it get worse?** A paired comparison to a baseline with a significance test
   and a practical threshold, wired into CI so a bad PR fails.
3. **Why?** Per-item diffs, outcomes (ok / refusal / error), cost and tokens,
   and the exact dataset, prompt and config versions behind every number.

## 2. Components (hexagonal)

| Port | Adapters | Notes |
|---|---|---|
| `Target` (`targets/base.py`) | `HttpTarget`, `ClaudeTarget`, `FakeTarget` | `config()` must be secret-free and complete: it is hashed into the cache key |
| `Grader` (`graders/base.py`) | exact, regex, json_schema, token_f1, contains, hit@k, mrr, ndcg@k, judge | Return `score in [0,1]` or `None` (ungradable) |
| `Judge` (`judges.py`) | `ClaudeJudge`, `FakeJudge` | Pointwise (1-5) and pairwise (A/B/tie) |
| `RunStore` (`storage/base.py`) | `MemoryStore`, `SqliteStore`, `PostgresStore` | Runs, item results, cache, prompts, baselines |

`container.py` is the only place that picks adapters from `Settings` (env prefix
`EVALP_`). `services.py` holds the use-cases shared by the CLI, the API and the CI gate,
so the three interfaces cannot drift apart.

## 3. Data flow of a run

```mermaid
sequenceDiagram
    participant U as CLI / API / CI
    participant S as EvalService
    participant R as Runner
    participant C as RunStore (cache)
    participant T as Target
    participant G as Graders / Judge
    U->>S: run_suite(suite, overrides)
    S->>S: load dataset (content hash), build target, graders, judge
    S->>R: run(...)
    R->>C: save RunRecord(status=running, dataset hash, target config hash, prompt sha)
    loop each item (Semaphore(concurrency))
        R->>C: cache_get(sha(dataset, target cfg, item))
        alt miss
            R->>T: invoke(item) with timeout
            T-->>R: TargetResponse / TargetError(retryable?)
            R->>R: retry with exponential backoff + jitter
            R->>C: cache_put (ok / refusal only, never errors)
        end
        R->>G: grade (judge verdicts cached by grader cfg + item + output)
        R->>C: save ItemResult
    end
    R->>R: per-metric bootstrap CI, totals (tokens, cost, errors, refusals, retries)
    R->>C: save RunRecord(status=completed)
```

### Scoring rules

- `outcome == "error"` (after retries) or `"refusal"` -> score 0 on every grader, and the
  run's totals count errors and refusals separately. The comparison emits a warning when
  the candidate had errors, so an outage is not misread as a quality regression.
- A grader that cannot grade (no reference, judge refused, judge output invalid) returns
  `None`; the item is excluded from that metric and reported as `n_ungraded`.
- Each grader also yields `passed` (thresholded), used by McNemar and pass rates.

## 4. Statistics

- **Per-run CI**: percentile bootstrap of the mean (2000 resamples by default, seeded so
  CI is deterministic).
- **Run vs baseline**: items are paired by id. Paired bootstrap on the per-item
  differences gives delta, a 95% CI and a two-sided p-value (null-shifted bootstrap).
  McNemar on pass/fail flags gives regressions (b) vs fixes (c), exact binomial below 25
  discordant pairs, chi-square with continuity correction above.
- **Verdict**: `regression` iff `p < alpha` **and** `delta < -max_drop`. `improvement`
  symmetrically. Significant but small -> `within_tolerance`. Otherwise
  `no_significant_change`. The gate also enforces an optional absolute `min_score`.
- **Judge calibration**: Cohen's kappa between judge pass/fail and human labels;
  `--min-kappa` turns it into a check.

Why bootstrap rather than a t-test: scores are bounded, often bimodal (0/1 for exact
match, retrieval hits), and n is small; the bootstrap makes no normality assumption.

## 5. Caching and versioning

| What | Key | Invalidated by |
|---|---|---|
| Target response | `sha256(dataset_hash, target_config_hash, item_id)` | any dataset edit, any target config change, a prompt content change |
| Judge verdict | `sha256(grader_config_hash, item json, output text)` | rubric edit, judge model/effort change, different output |
| Dataset version | `sha256` of canonical JSON of items sorted by id | content changes only (not order or whitespace) |
| Prompt version | `name@version` + content `sha256` | a silent edit is visible as a new sha under the same label |

Errors are never cached, so a retry after an outage re-calls only the failed items.
The Message Batches path (`batch.py`) writes into the same target cache, so a batch
collected offline turns the next `evalp run` into a pure cache read.

## 6. Claude usage

- `thinking={"type": "adaptive"}`, `output_config={"effort": ...}` (default `medium`).
  No sampling parameters, no prefill, no forced `tool_choice`.
- Judge output constrained by `output_config.format` (JSON schema), then validated with
  pydantic (range checks the schema cannot express, e.g. score 1-5).
- Beta endpoint with `server-side-fallback-2026-07-01` + `fallbacks="default"`;
  `stop_reason` is checked before content; `refusal` is its own outcome.
- The judge rubric and the target's system prompt carry `cache_control: ephemeral`.
- Cost: list prices per model in `pricing.py`; cache reads/writes priced separately;
  batch results at 50%.

## 7. Failure modes

| Failure | Behaviour |
|---|---|
| Target 429/5xx/timeout | Retries with backoff (+ SDK's own retries for Claude); then `error` outcome, run continues |
| Target 4xx / bad response shape | Not retried; `error` outcome with message |
| Adapter bug (unexpected exception) | Caught per item; `error` outcome; run completes |
| Grader bug | Caught per grader; `None` score with the error in details |
| Judge refusal / invalid JSON | `None` score (ungraded), counted |
| Process killed mid-run | Run stays `running`; re-running hits the cache for finished items |
| Dataset changed vs baseline | Comparison over overlapping ids, with a warning |

## 8. Deployment

- Docker: multi-stage build, non-root uid 10001, health check, `/data` volume for SQLite.
- docker-compose: API + Postgres + Prometheus.
- Kubernetes: Deployment (read-only root FS), Service, HPA (CPU), PDB, and a nightly
  `CronJob` that evaluates the production RAG service over HTTP; a regression fails the
  Job (exit 1) for alerting. Results land in Postgres and appear in the API/reports.
- Metrics: `evalp_runs_total`, `evalp_items_total{outcome,cached}`,
  `evalp_target_seconds`, `evalp_cost_usd_total{kind}`, `evalp_primary_score`, HTTP
  request counters/latency.

## 9. Scaling notes

The runner is I/O bound; throughput is set by `concurrency` and the target's rate
limits. For thousands of items against Claude, the Batches path is cheaper and avoids
rate limits entirely. API-started runs execute in-process (`asyncio` tasks); with
multiple replicas you'd move run execution to a queue + workers (the same pattern as
the sibling RAG platform's ingestion) so a pod restart doesn't orphan a run.
