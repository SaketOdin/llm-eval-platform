.PHONY: install lint test eval gate baseline report demo run up down

install:
	pip install -e ".[dev,postgres]"

lint:
	ruff check . && mypy evalp

test:
	pytest -q

# Self-eval gate exactly as CI runs it (offline: fake target + fake judge).
gate:
	evalp --db .ci-eval.db gate evals/suites/rag_ci.toml --baseline evals/baselines/rag_ci.json --report report.html

eval: gate
	evalp --db .ci-eval.db calibrate evals/datasets/judge_labels.jsonl --rubric evals/rubrics/rag_correctness.md --judge fake

# Re-record the committed CI baseline (do this deliberately, in its own PR).
baseline:
	rm -f .baseline.db && evalp --db .baseline.db run evals/suites/rag_ci.toml --tag baseline --export evals/baselines/rag_ci.json

report:
	evalp report --suite rag-ci --out report.html

# Regenerate docs/demo/report.html from fake-target runs (clearly labelled as demo data).
demo:
	python scripts/make_demo_report.py

run:
	uvicorn evalp.main:app --reload

up:
	docker compose up --build -d

down:
	docker compose down -v
