# LLM Eval Platform

**How do you know your AI app works, and that it didn't just get worse?**

`llm-eval-platform` (`evalp`) is an evaluation and quality-observability service for
LLM applications. It runs versioned eval datasets against any "system under test"
(an HTTP endpoint, a Claude prompt, or a fake for tests), grades the outputs with
deterministic, reference-based, retrieval and LLM-as-judge graders, and answers the
question every prompt change raises: *is this drop real, or noise?* with confidence
intervals and paired significance tests. A CI gate fails the PR when quality
regresses significantly.

![CI](https://github.com/SaketOdin/llm-eval-platform/actions/workflows/ci.yml/badge.svg)
![Eval gate](https://github.com/SaketOdin/llm-eval-platform/actions/workflows/eval-gate.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Highlights

| Area | What's implemented |
|---|---|
| **Datasets** | JSONL eval sets, versioned by a content hash of the canonicalised items (reordering/reformatting doesn't change the version; editing any field does); explicit or hash-assigned stable splits |
| **Targets** | Pluggable adapters: `http` (POST a templated JSON payload to any endpoint, JSONPath-lite extraction of answer + retrieved ids, secrets via `${ENV}` never stored), `claude` (prompt version + model + effort), `fake` (deterministic, with controllable degradation/noise/failures/refusals) |
| **Graders** | Exact, regex, JSON Schema (2020-12), token F1 (SQuAD), contains, Hit@k, MRR, nDCG@k (graded relevance), pointwise LLM judge with a rubric; pairwise judge comparison |
| **Judge reliability** | Structured judge output (`output_config.format` JSON schema + pydantic validation), position swap on every pairwise call (inconsistent verdicts become ties and are counted), cached rubric system prompt, Cohen's kappa vs human labels (`evalp calibrate`) |
| **Statistics** | Bootstrap CIs per metric; paired bootstrap (delta, CI, p) and McNemar (exact / chi-square) for run-vs-baseline; regression = significant **and** larger than a practical threshold |
| **Runner** | asyncio with a concurrency limit, per-item timeout, retries with exponential backoff + jitter, token and cost accounting, result cache keyed by (dataset hash, target config hash, item id), judge-verdict cache |
| **Registry** | Prompt versions in git (`name@version`), content-hashed and recorded with model + params on every run |
| **Storage** | SQLite by default, in-memory for tests, Postgres adapter (JSONB) for shared history |
| **Interfaces** | CLI (`evalp run / compare / report / gate / calibrate / pairwise / batch`), FastAPI service (start runs, fetch results, compare, HTML report), single-file HTML report with inline-SVG charts |
| **Claude** | Adaptive thinking, configurable effort, server-side refusal fallback, refusals recorded as their own outcome, prompt caching, Message Batches path (50% cheaper) that pre-fills the result cache |
| **Delivery** | Multi-stage non-root Docker image, docker-compose, Kubernetes (Deployment, Service, HPA, PDB, nightly eval CronJob), GitHub Actions CI + an example eval-gate workflow |

## Architecture

```mermaid
flowchart LR
    subgraph Interfaces
      CLI[evalp CLI]
      API[FastAPI]
      GATE[CI gate]
    end
    CLI & API & GATE --> SVC[EvalService]
    SVC --> RUN[Async runner<br/>concurrency, retries, cache]
    RUN --> T{{Target port}}
    T --> HT[HTTP target] --> APP[(Your LLM app<br/>e.g. enterprise-rag-platform)]
    T --> CT[Claude target] --> CL[Claude API]
    T --> FT[Fake target]
    RUN --> G{{Graders}}
    G --> DG[exact / regex / JSON schema / F1 / contains]
    G --> RG[Hit@k / MRR / nDCG]
    G --> JG[LLM judge] --> J{{Judge port}} --> CL
    RUN --> S{{RunStore port}}
    S --> SQ[(SQLite)] & PG[(Postgres)] & MEM[(Memory)]
    SVC --> CMP[Stats: bootstrap CI,<br/>paired bootstrap, McNemar]
    CMP --> REP[HTML report / markdown summary / exit code]
```

Ports-and-adapters throughout; one composition root (`evalp/container.py`). Full design,
data flow and failure modes: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** ·
Decisions: [docs/adr](docs/adr) · Interview prep: [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)

## Quick start

### 1. Offline (no API key, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                                            # full test suite
evalp run evals/suites/rag_ci.toml                   # fake target + fake judge
evalp run evals/suites/rag_ci.toml --set target.degrade=0.3   # simulate a bad change
evalp report --suite rag-ci --out report.html        # scores over time + per-item diff
```

### 2. Against Claude

```bash
ant auth login        # or: export ANTHROPIC_API_KEY=...
evalp run evals/suites/rag_claude.toml                                   # prompt rag_answer@v1
evalp run evals/suites/rag_claude.toml --set target.prompt=rag_answer@v2 # candidate prompt
evalp runs --suite rag-claude
evalp compare <v1 run id> <v2 run id> --suite evals/suites/rag_claude.toml
evalp pairwise <v1 run id> <v2 run id> --suite evals/suites/rag_claude.toml   # judge, position-swapped
```

### 3. Against the sibling RAG service over HTTP

```bash
# in ../enterprise-rag-platform: uvicorn app.main:app, then upload data/sample/*.md
RAG_API_KEY=dev-key evalp run evals/suites/rag_http.toml
```

### 4. As a service

```bash
uvicorn evalp.main:app --reload          # http://localhost:8000/docs
curl -X POST localhost:8000/v1/runs -H 'content-type: application/json' \
     -d '{"suite": "rag_ci", "overrides": {"target.degrade": 0.3}}'
curl localhost:8000/v1/runs/<run_id>
curl "localhost:8000/v1/compare?baseline=<id>&candidate=<id>&suite=rag_ci"
open http://localhost:8000/v1/runs/<run_id>/report
```

## "Is this drop real or noise?" (actual output)

Everything below was produced by the commands shown, on the bundled 30-item test split,
with the **fake target** (it answers from reference data; `degrade` makes a
deterministic fraction of items wrong). The numbers illustrate the statistics, not
any model's quality.

Same configuration as the committed baseline:

```
$ evalp gate evals/suites/rag_ci.toml --baseline evals/baselines/rag_ci.json
  token_f1: 0.9333 -> 0.9333  delta=+0.0000 CI[+0.0000, +0.0000] p=1.0000 n=30  mcnemar b=0 c=0 p=1.0000  => no_significant_change
GATE PASSED                                                         (exit 0)
```

Three of 30 items break (`--set target.degrade=0.2`): a 9-point drop that is **not**
significant at n=30. The gate passes, and the output says why:

```
  token_f1: 0.9333 -> 0.8400  delta=-0.0933 CI[-0.2133, +0.0000] p=0.1034 n=30  mcnemar b=3 c=0 p=0.2500  => no_significant_change
  worst items: rag-021(-1.00), rag-033(-1.00), rag-019(-0.80)
GATE PASSED                                                         (exit 0)
```

Six of 30 items break (`--set target.degrade=0.3`): significant on every gated metric.

```
  token_f1: 0.9333 -> 0.7400  delta=-0.1933 CI[-0.3333, -0.0667] p=0.0090 n=30  mcnemar b=6 c=0 p=0.0312  => regression
  hit@1: 1.0000 -> 0.8000  delta=-0.2000 CI[-0.3342, -0.0667] p=0.0120 n=30  mcnemar b=6 c=0 p=0.0312  => regression
  judge: 0.9250 -> 0.7333  delta=-0.1917 CI[-0.3333, -0.0667] p=0.0090 n=30  mcnemar b=6 c=0 p=0.0312  => regression
GATE FAILED: token_f1: dropped -0.1933 (95% CI -0.3333..-0.0667, p=0.0090); ...   (exit 1)
```

The lesson the middle case teaches: **30 items cannot reliably detect a 10-point
regression.** If that matters, grow the eval set; don't lower the bar. A demo HTML report
built the same way (fake target, labelled as such) is in
[docs/demo/report.html](docs/demo/report.html) (`make demo` regenerates it).

## Suites

A suite (TOML) binds dataset + split, target, graders, primary metric and gate:

```toml
name = "rag-ci"
dataset = "../datasets/rag_qa.jsonl"
split = "test"
primary_metric = "token_f1"

[target]
type = "fake"          # or "http" / "claude" (prompt = "rag_answer@v1", model, effort)

[[graders]]
type = "token_f1"
[[graders]]
type = "hit_at_k"
k = 1
[[graders]]
type = "judge"
rubric_file = "../rubrics/rag_correctness.md"

[gate]
alpha = 0.05       # significance level
max_drop = 0.02    # smallest drop that matters
min_score = 0.6    # absolute floor for the primary metric
metrics = ["token_f1", "hit@1", "judge"]
```

Any field can be overridden per run: `--set target.model=claude-sonnet-5-5`.

## CLI

| Command | What it does |
|---|---|
| `evalp run SUITE [--set k=v] [--export bundle.json]` | Run a suite, store results, print metrics with 95% CIs |
| `evalp compare BASE CAND [--suite S] [--fail-on-regression]` | Paired comparison (run ids or exported bundles) |
| `evalp gate SUITE --baseline bundle.json [--report r.html]` | Run + compare; exit 1 on significant regression; writes `$GITHUB_STEP_SUMMARY` |
| `evalp report --suite NAME --out r.html` | Static HTML: score history, latest metrics, per-item diff |
| `evalp calibrate labels.jsonl --rubric r.md [--min-kappa 0.6]` | Judge vs human agreement (Cohen's kappa) |
| `evalp pairwise BASE CAND --suite S` | Pairwise judge with position swap; win rate with CI |
| `evalp batch submit/status/collect` | Message Batches path for big Claude runs (fills the result cache) |
| `evalp runs`, `export`, `baseline`, `dataset` | History, bundles, stored baselines, dataset version info |

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/suites` | Suites available in `EVALP_SUITES_DIR` |
| `POST` | `/v1/runs` | `{suite, overrides?, tags?}` -> `202 {run_id}`; runs in the background |
| `GET` | `/v1/runs`, `/v1/runs/{id}`, `/v1/runs/{id}/items` | History, run record (metrics, CIs, cost), per-item results |
| `GET` | `/v1/compare?baseline=&candidate=&suite=` | Regression check |
| `GET` | `/v1/runs/{id}/report` | HTML report |
| `PUT` | `/v1/suites/{suite}/baseline/{run_id}` | Pin a baseline |
| `GET` | `/v1/prompts` | Prompt versions seen in runs |
| `GET` | `/healthz` `/readyz` `/metrics` | Probes, Prometheus metrics |

API-started runs accept only an allowlist of overrides (model, effort, prompt, split...),
so a caller cannot repoint an HTTP target (SSRF) or swap the dataset.

## Design decisions

- **Significance *and* effect size gate a PR.** Significant-but-tiny drops on huge sets
  and big-but-noisy drops on tiny sets both pass; the CLI says which case you're in.
  ([ADR 0001](docs/adr/0001-paired-tests-for-regression-gating.md))
- **Paired tests, not overlapping CIs.** Both runs see the same items; pairing removes
  item difficulty variance and is far more sensitive.
- **Errors and refusals score 0 but are counted separately**, so an outage or a safety
  classifier change shows up as what it is, not as "the model got dumber".
- **Judge outputs are structured and calibrated before they gate.** Kappa vs human labels,
  position swap, cached rubric. ([ADR 0002](docs/adr/0002-llm-judge-reliability.md))
- **Cache by content, not by run.** Key = (dataset hash, target config hash, item id);
  adding a grader re-grades from cache at zero API cost; a prompt edit invalidates
  automatically because the prompt's content hash is part of the target config.
  ([ADR 0003](docs/adr/0003-content-addressed-result-cache.md))
- **SQLite by default.** Zero-ops for laptops and CI; Postgres when several API replicas
  and the nightly CronJob share history. Baselines for CI are committed JSON bundles,
  because CI databases are ephemeral.

## Project layout

```
evalp/
  domain.py       Pydantic models: items, responses, grades, runs, bundles
  datasets.py     JSONL loading, content hashing, splits
  prompts.py      Prompt registry + templating
  targets/        Target port + http / claude / fake adapters
  graders/        Deterministic, reference, retrieval and judge graders
  judges.py       Claude + fake judges, structured output, position swap
  runner.py       Async runner: concurrency, retries, caching, accounting
  stats.py        Bootstrap CI, paired bootstrap, McNemar, Cohen's kappa
  compare.py      Regression check + pairwise comparison
  calibration.py  Judge-vs-human agreement
  batch.py        Message Batches path
  storage/        RunStore port + memory / SQLite / Postgres
  report.py       Single-file HTML report (inline SVG)
  api.py main.py  FastAPI service
  cli.py          evalp CLI
  container.py    Composition root
evals/            Datasets, suites, prompts, rubrics, committed CI baseline
deploy/           Kubernetes manifests (incl. nightly CronJob), Prometheus config
docs/             Architecture, ADRs, interview guide, demo report
tests/            Unit tests (graders, stats), runner, storage, API and CLI tests
```

## Configuration

Environment variables prefixed `EVALP_` (see `evalp/config.py`, `.env.example`):
`EVALP_STORE_BACKEND` (`sqlite`/`memory`/`postgres`), `EVALP_JUDGE_PROVIDER`
(`fake`/`claude`), `EVALP_JUDGE_MODEL`, `EVALP_JUDGE_EFFORT`, `EVALP_TARGET_MODEL`,
`EVALP_CONCURRENCY`, `EVALP_MAX_RETRIES`, `EVALP_API_KEYS`. Claude credentials come from
`ant auth login` or `ANTHROPIC_API_KEY`.

## What is and isn't verified

- Verified locally: lint, type check, the full test suite and the offline self-eval gate
  (the same commands CI runs). All Claude-facing code is tested against a fake client that
  asserts the request shape; **no live Claude run results are included in this repo.**
- Not yet verified: the Postgres adapter (a CI job with a Postgres service is defined
  for it), the Docker image build, and the Kubernetes manifests.

## Built with

Python 3.12 · FastAPI · Pydantic · Anthropic Claude API · SQLite / PostgreSQL ·
jsonschema · structlog · Prometheus · Docker · Kubernetes · GitHub Actions.

Designed and directed by Saket Gupta; code largely written with Claude (AI pair-programmer). Design decisions are documented in `docs/`.

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It installs the dependencies and starts Postgres next to it, reachable on `localhost`, so the commands below work as-is:

```bash
pytest -q   # includes the integration tests against the real services
```

Ports forwarded to your machine: 8000. The same setup is built and tested in CI (`.github/workflows/devcontainer.yml`).

## License

MIT
