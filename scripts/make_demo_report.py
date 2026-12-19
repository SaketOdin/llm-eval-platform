"""Build docs/demo/report.html from a series of FAKE-target runs.

The fake target answers from reference data; ``degrade`` controls how many answers
it deliberately gets wrong. The resulting report is a demo of the report format,
not a measurement of any model, and it says so in a banner.

    python scripts/make_demo_report.py
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from evalp.config import Settings
from evalp.container import build_container
from evalp.report import render_report
from evalp.suite import load_suite

ROOT = Path(__file__).resolve().parents[1]
STEPS = [0.0, 0.0, 0.05, 0.1, 0.05, 0.3]  # a "bad PR" lands at the end


async def main() -> None:
    settings = Settings(store_backend="memory", judge_provider="fake", prompts_dir=str(ROOT / "evals" / "prompts"))
    c = build_container(settings)
    await c.start()
    runs = []
    for n, degrade in enumerate(STEPS):
        suite = load_suite(ROOT / "evals" / "suites" / "rag_ci.toml", [f"target.degrade={degrade}", f"target.seed={7}"])
        run = await c.service.run_suite(suite, tags=[f"demo-step-{n}", f"degrade={degrade}"])
        runs.append(run)
        print(f"step {n}: degrade={degrade} run={run.run_id} token_f1={run.metrics['token_f1'].mean:.4f}")
    base = await c.service.bundle(runs[0].run_id)
    cand = await c.service.bundle(runs[-1].run_id)
    cmp = c.service.compare(base, cand, load_suite(ROOT / "evals" / "suites" / "rag_ci.toml"))
    out = ROOT / "docs" / "demo" / "report.html"
    out.write_text(render_report("rag-ci", runs, comparison=cmp), encoding="utf-8")
    print(f"gate_passed={cmp.gate_passed}; wrote {out.relative_to(ROOT)}")
    await c.close()


if __name__ == "__main__":
    asyncio.run(main())
