"""``evalp`` command-line interface.

    evalp run evals/suites/rag_ci.toml --set target.degrade=0.2 --tag experiment
    evalp compare <baseline run id | bundle.json> <candidate run id | bundle.json>
    evalp report --suite rag-ci --out report.html
    evalp gate evals/suites/rag_ci.toml --baseline evals/baselines/rag_ci.json
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from evalp.calibration import calibrate, load_labels
from evalp.compare import Comparison
from evalp.config import Settings
from evalp.container import Container, build_container
from evalp.datasets import load_dataset
from evalp.domain import RunBundle, RunRecord
from evalp.observability import configure_logging
from evalp.report import render_report
from evalp.services import build_judge
from evalp.suite import load_suite

EXIT_OK, EXIT_REGRESSION, EXIT_ERROR = 0, 1, 2


def _settings(args: argparse.Namespace) -> Settings:
    overrides: dict[str, object] = {}
    if getattr(args, "db", None):
        overrides["sqlite_path"] = args.db
        overrides["store_backend"] = "sqlite"
    if getattr(args, "store", None):
        overrides["store_backend"] = args.store
    if getattr(args, "no_cache", False):
        overrides["cache_enabled"] = False
    return Settings(**overrides)  # type: ignore[arg-type]


def _print_run(run: RunRecord) -> None:
    print(f"run {run.run_id}  suite={run.suite}  status={run.status}")
    print(f"  dataset {run.dataset_name}@{run.dataset_hash[:12]} split={run.split}  target={run.target_type} "
          f"model={run.model or '-'}" + (f" prompt={run.prompt.name}@{run.prompt.version}" if run.prompt else ""))
    width = max((len(n) for n in run.metrics), default=6)
    print(f"  {'metric'.ljust(width)}   mean    95% CI            pass    n  ungraded")
    for name, m in run.metrics.items():
        mark = "*" if name == run.primary_metric else " "
        ci = f"[{m.ci_low:.3f}, {m.ci_high:.3f}]" if m.ci_low is not None and m.ci_high is not None else "-"
        mean = f"{m.mean:.3f}" if m.mean is not None else "  -  "
        pr = f"{m.pass_rate:.3f}" if m.pass_rate is not None else "  -  "
        print(f" {mark}{name.ljust(width)}  {mean}  {ci:<16}  {pr}  {m.n:>3}  {m.n_ungraded:>3}")
    t = run.totals
    print(f"  items={t.items} cached={t.cached_items} errors={t.errors} refusals={t.refusals} retries={t.retries} "
          f"tokens(target in/out)={t.target_input_tokens}/{t.target_output_tokens} "
          f"cost=${t.total_cost_usd:.4f} wall={t.wall_seconds:.2f}s")


def _print_comparison(cmp: Comparison) -> None:
    print(f"compare baseline={cmp.baseline_run} candidate={cmp.candidate_run} "
          f"(paired bootstrap, alpha={cmp.alpha}, max_drop={cmp.max_drop})")
    for w in cmp.warnings:
        print(f"  warning: {w}")
    for m in cmp.metrics:
        if m.delta is None:
            print(f"  {m.metric}: insufficient data")
            continue
        mc = f"  mcnemar b={m.mcnemar.regressions} c={m.mcnemar.fixes} p={m.mcnemar.p_value:.4f}" if m.mcnemar else ""
        print(f"  {m.metric}: {m.baseline_mean:.4f} -> {m.candidate_mean:.4f}  delta={m.delta:+.4f} "
              f"CI[{m.ci_low:+.4f}, {m.ci_high:+.4f}] p={m.p_value:.4f} n={m.n_paired}{mc}  => {m.verdict}")
    worst = [d for d in cmp.item_diffs if d.delta is not None and d.delta < 0][:5]
    if worst:
        print("  worst items: " + ", ".join(f"{d.item_id}({d.delta:+.2f})" for d in worst))
    print("GATE PASSED" if cmp.gate_passed else "GATE FAILED: " + "; ".join(cmp.reasons))


def _markdown(cmp: Comparison, run: RunRecord) -> str:
    lines = [
        f"## Eval gate: {'passed' if cmp.gate_passed else 'FAILED'} ({cmp.suite})",
        "",
        f"Candidate run `{run.run_id}` vs baseline `{cmp.baseline_run}` - paired bootstrap, alpha {cmp.alpha}, "
        f"minimum meaningful drop {cmp.max_drop}.",
        "",
        "| Metric | Baseline | Candidate | Delta | 95% CI | p | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in cmp.metrics:
        if m.delta is None:
            lines.append(f"| {m.metric} | - | - | - | - | - | {m.verdict} |")
            continue
        lines.append(
            f"| {m.metric} | {m.baseline_mean:.4f} | {m.candidate_mean:.4f} | {m.delta:+.4f} | "
            f"{m.ci_low:+.4f}..{m.ci_high:+.4f} | {m.p_value:.4f} | {m.verdict} |"
        )
    lines += [""] + [f"- {r}" for r in cmp.reasons] + [f"- warning: {w}" for w in cmp.warnings]
    return "\n".join(lines) + "\n"


async def _load_bundle(c: Container, ref: str) -> RunBundle:
    p = Path(ref)
    if p.suffix == ".json" and p.exists():
        return RunBundle.model_validate_json(p.read_text(encoding="utf-8"))
    return await c.service.bundle(ref)


# ----------------------------------------------------------------------------- commands


async def cmd_run(c: Container, args: argparse.Namespace) -> int:
    suite = load_suite(args.suite, args.set)
    run = await c.service.run_suite(suite, tags=args.tag)
    if args.json:
        print(run.model_dump_json(indent=2))
    else:
        _print_run(run)
    if args.export:
        bundle = await c.service.bundle(run.run_id)
        Path(args.export).write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
        print(f"exported bundle to {args.export}")
    return EXIT_OK


async def cmd_compare(c: Container, args: argparse.Namespace) -> int:
    base = await _load_bundle(c, args.baseline)
    cand = await _load_bundle(c, args.candidate)
    suite = load_suite(args.suite) if args.suite else None
    cmp = c.service.compare(base, cand, suite)
    if args.json:
        print(cmp.model_dump_json(indent=2))
    else:
        _print_comparison(cmp)
    return EXIT_REGRESSION if (args.fail_on_regression and not cmp.gate_passed) else EXIT_OK


async def cmd_gate(c: Container, args: argparse.Namespace) -> int:
    suite = load_suite(args.suite, args.set)
    baseline = await _load_bundle(c, args.baseline)
    run, cmp = await c.service.gate(suite, baseline)
    _print_run(run)
    _print_comparison(cmp)
    md = _markdown(cmp, run)
    summary_path = args.summary_md or os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(md)
    if args.report:
        history = [
            r for r in reversed(await c.store.list_runs(suite.name, limit=args.limit)) if r.run_id != baseline.run.run_id
        ]
        Path(args.report).write_text(render_report(suite.name, [baseline.run, *history], comparison=cmp), encoding="utf-8")
        print(f"report written to {args.report}")
    return EXIT_OK if cmp.gate_passed else EXIT_REGRESSION


async def cmd_report(c: Container, args: argparse.Namespace) -> int:
    runs = [r for r in reversed(await c.store.list_runs(args.suite, limit=args.limit)) if r.status == "completed"]
    if not runs:
        print(f"no completed runs for suite {args.suite!r}", file=sys.stderr)
        return EXIT_ERROR
    cmp = None
    base_ref = args.baseline or await c.store.get_baseline(args.suite)
    if base_ref is None and len(runs) >= 2:
        base_ref = runs[-2].run_id
    if base_ref:
        base = await _load_bundle(c, base_ref)
        cand = await c.service.bundle(runs[-1].run_id)
        if base.run.run_id != cand.run.run_id:
            cmp = c.service.compare(base, cand)
    Path(args.out).write_text(render_report(args.suite, runs, comparison=cmp), encoding="utf-8")
    print(f"report written to {args.out} ({len(runs)} runs)")
    return EXIT_OK


async def cmd_export(c: Container, args: argparse.Namespace) -> int:
    bundle = await c.service.bundle(args.run_id)
    Path(args.out).write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    print(f"exported {args.run_id} ({len(bundle.items)} items) to {args.out}")
    return EXIT_OK


async def cmd_runs(c: Container, args: argparse.Namespace) -> int:
    for r in await c.store.list_runs(args.suite, limit=args.limit):
        m = r.metrics.get(r.primary_metric)
        score = f"{m.mean:.4f}" if m and m.mean is not None else "-"
        print(f"{r.run_id}  {r.started_at:%Y-%m-%d %H:%M}  {r.suite:<16} {r.status:<9} {r.primary_metric}={score}  "
              f"{r.target_type}/{r.model or '-'}  {','.join(r.tags)}")
    return EXIT_OK


async def cmd_baseline(c: Container, args: argparse.Namespace) -> int:
    if args.run_id:
        await c.store.set_baseline(args.suite, args.run_id)
        print(f"baseline for {args.suite} = {args.run_id}")
    else:
        print(await c.store.get_baseline(args.suite) or "(none)")
    return EXIT_OK


async def cmd_calibrate(c: Container, args: argparse.Namespace) -> int:
    judge = build_judge({"type": args.judge} if args.judge else {}, c.settings)
    rubric = Path(args.rubric).read_text(encoding="utf-8")
    report = await calibrate(judge, rubric, load_labels(args.labels), pass_threshold=args.threshold)
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(f"judge={report.judge} n={report.n} failed={report.n_failed}")
        agree = f"{report.agreement:.3f}" if report.agreement is not None else "-"
        kappa = f"{report.kappa:.3f}" if report.kappa is not None else "-"
        print(f"  agreement={agree} cohen_kappa={kappa} confusion={report.confusion} cost=${report.cost_usd:.4f}")
        if report.disagreements:
            print(f"  disagreements: {', '.join(report.disagreements)}")
    if args.min_kappa is not None and (report.kappa is None or report.kappa < args.min_kappa):
        print(f"FAILED: kappa below {args.min_kappa}")
        return EXIT_REGRESSION
    return EXIT_OK


async def cmd_pairwise(c: Container, args: argparse.Namespace) -> int:
    suite = load_suite(args.suite)
    base = await _load_bundle(c, args.baseline)
    cand = await _load_bundle(c, args.candidate)
    s = await c.service.pairwise(base, cand, suite)
    print(s.model_dump_json(indent=2))
    return EXIT_OK


async def cmd_dataset(c: Container, args: argparse.Namespace) -> int:
    ds = load_dataset(args.path)
    print(f"{ds.version}  items={len(ds.items)}  sha256={ds.content_hash}")
    for split, n in sorted(ds.split_counts().items()):
        print(f"  {split}: {n}")
    return EXIT_OK


async def cmd_batch(c: Container, args: argparse.Namespace) -> int:
    import anthropic

    from evalp.batch import BatchManifest, batch_status, collect_batch, submit_batch
    from evalp.targets.claude import ClaudeTarget

    client = anthropic.AsyncAnthropic()
    if args.action == "submit":
        suite = load_suite(args.ref, args.set)
        target = c.service.target_factory(suite.target, c.prompts, c.settings)
        if not isinstance(target, ClaudeTarget):
            print("batch mode requires a claude target", file=sys.stderr)
            return EXIT_ERROR
        manifest = await submit_batch(client, target, load_dataset(suite.dataset_path()), suite.split)
        Path(args.out).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        print(f"submitted batch {manifest.batch_id} ({len(manifest.custom_ids)} requests); manifest -> {args.out}")
        return EXIT_OK
    manifest = BatchManifest.model_validate_json(Path(args.ref).read_text(encoding="utf-8"))
    if args.action == "status":
        print(await batch_status(client, manifest.batch_id))
        return EXIT_OK
    counts = await collect_batch(client, manifest, c.store)
    print(f"collected batch {manifest.batch_id}: {counts}")
    return EXIT_OK


COMMANDS = {
    "run": cmd_run,
    "compare": cmd_compare,
    "gate": cmd_gate,
    "report": cmd_report,
    "export": cmd_export,
    "runs": cmd_runs,
    "baseline": cmd_baseline,
    "calibrate": cmd_calibrate,
    "pairwise": cmd_pairwise,
    "dataset": cmd_dataset,
    "batch": cmd_batch,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evalp", description="LLM evaluation and regression gating")
    p.add_argument("--db", help="SQLite database path (default: EVALP_SQLITE_PATH or evalp.db)")
    p.add_argument("--store", choices=["memory", "sqlite", "postgres"], help="storage backend override")
    sub = p.add_subparsers(dest="command", required=True)

    def with_set(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a suite field")

    sp = sub.add_parser("run", help="run a suite")
    sp.add_argument("suite")
    with_set(sp)
    sp.add_argument("--tag", action="append", default=[])
    sp.add_argument("--no-cache", action="store_true")
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--export", help="also write the run bundle (run + items) to this JSON file")

    sp = sub.add_parser("compare", help="compare a candidate run to a baseline")
    sp.add_argument("baseline", help="run id or bundle .json")
    sp.add_argument("candidate", help="run id or bundle .json")
    sp.add_argument("--suite", help="suite file (for gate metrics/thresholds)")
    sp.add_argument("--fail-on-regression", action="store_true")
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("gate", help="run a suite and fail (exit 1) on a significant regression")
    sp.add_argument("suite")
    sp.add_argument("--baseline", required=True, help="baseline bundle .json or run id")
    with_set(sp)
    sp.add_argument("--report", help="write an HTML report here")
    sp.add_argument("--summary-md", help="append a markdown summary here (default: $GITHUB_STEP_SUMMARY)")
    sp.add_argument("--limit", type=int, default=30)
    sp.add_argument("--no-cache", action="store_true")

    sp = sub.add_parser("report", help="write a static HTML report for a suite")
    sp.add_argument("--suite", required=True)
    sp.add_argument("--out", default="report.html")
    sp.add_argument("--limit", type=int, default=30)
    sp.add_argument("--baseline", help="baseline run id or bundle (default: stored baseline, else previous run)")

    sp = sub.add_parser("export", help="export a run bundle as JSON (e.g. to commit as a CI baseline)")
    sp.add_argument("run_id")
    sp.add_argument("--out", required=True)

    sp = sub.add_parser("runs", help="list recent runs")
    sp.add_argument("--suite")
    sp.add_argument("--limit", type=int, default=20)

    sp = sub.add_parser("baseline", help="get or set the stored baseline run for a suite")
    sp.add_argument("suite")
    sp.add_argument("run_id", nargs="?")

    sp = sub.add_parser("calibrate", help="judge vs human agreement (Cohen's kappa)")
    sp.add_argument("labels")
    sp.add_argument("--rubric", required=True)
    sp.add_argument("--judge", choices=["fake", "claude"])
    sp.add_argument("--threshold", type=int, default=4)
    sp.add_argument("--min-kappa", type=float)
    sp.add_argument("--json", action="store_true")

    sp = sub.add_parser("pairwise", help="pairwise LLM-judge comparison with position swap")
    sp.add_argument("baseline")
    sp.add_argument("candidate")
    sp.add_argument("--suite", required=True)

    sp = sub.add_parser("dataset", help="show a dataset's version hash and split sizes")
    sp.add_argument("path")

    sp = sub.add_parser("batch", help="Message Batches path for a claude target (50%% cheaper)")
    sp.add_argument("action", choices=["submit", "status", "collect"])
    sp.add_argument("ref", help="suite file (submit) or manifest file (status/collect)")
    sp.add_argument("--out", default="batch_manifest.json")
    with_set(sp)
    return p


async def _main(args: argparse.Namespace) -> int:
    settings = _settings(args)
    configure_logging(settings.env)
    c = build_container(settings)
    await c.start()
    try:
        return await COMMANDS[args.command](c, args)
    finally:
        await c.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_main(args))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
