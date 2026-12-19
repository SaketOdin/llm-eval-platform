"""Static, single-file HTML report: scores over time (inline SVG, no JS library),
latest-run metrics, and a per-item diff against a baseline. Every value taken
from run data is HTML-escaped (model outputs are untrusted)."""

from __future__ import annotations

from html import escape

from evalp.compare import Comparison
from evalp.domain import MetricSummary, RunRecord, utcnow

CSS = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:2rem auto;max-width:1100px;
color:#1f2328;padding:0 1rem}
h1{font-size:1.5rem;margin-bottom:.2rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #d0d7de;
padding-bottom:.3rem}
.muted{color:#656d76;font-size:.9rem}
.banner{background:#fff8c5;border:1px solid #d4a72c;padding:.6rem .9rem;border-radius:6px;margin:1rem 0}
table{border-collapse:collapse;width:100%;font-size:.88rem;margin-top:.5rem}
th,td{border-bottom:1px solid #d8dee4;padding:.35rem .5rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}td.num{text-align:right;font-variant-numeric:tabular-nums}
.bad{color:#cf222e;font-weight:600}.good{color:#1a7f37;font-weight:600}
.pill{display:inline-block;padding:.05rem .45rem;border-radius:999px;font-size:.78rem;background:#eaeef2}
.pill.regression{background:#ffebe9;color:#cf222e}.pill.improvement{background:#dafbe1;color:#1a7f37}
.pill.pass{background:#dafbe1;color:#1a7f37}.pill.fail{background:#ffebe9;color:#cf222e}
pre{white-space:pre-wrap;margin:0;font-size:.8rem;max-width:360px}
svg text{font-size:11px;fill:#656d76}
"""


def _fmt(x: float | None, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def score_chart(runs: list[RunRecord], metric: str, width: int = 1000, height: int = 260) -> str:
    """Line chart of ``metric`` per run (oldest -> newest) with 95% CI whiskers."""
    pts: list[tuple[RunRecord, MetricSummary]] = []
    for r in runs:
        ms = r.metrics.get(metric)
        if ms is not None and ms.mean is not None:
            pts.append((r, ms))
    if not pts:
        return '<p class="muted">No scored runs yet.</p>'
    left, right, top, bottom = 48, 16, 12, 36
    w, h = width - left - right, height - top - bottom

    def x(i: int) -> float:
        return left + (w / 2 if len(pts) == 1 else w * i / (len(pts) - 1))

    def y(v: float) -> float:
        return top + h * (1 - max(0.0, min(1.0, v)))

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{escape(metric)} over time">']
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        parts.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="#eaeef2"/>'
            f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end">{tick:.2f}</text>'
        )
    line = " ".join(f"{x(i):.1f},{y(m.mean or 0):.1f}" for i, (_, m) in enumerate(pts))
    parts.append(f'<polyline points="{line}" fill="none" stroke="#0969da" stroke-width="2"/>')
    for i, (r, m) in enumerate(pts):
        cx = x(i)
        if m.ci_low is not None and m.ci_high is not None:
            parts.append(
                f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(m.ci_low):.1f}" y2="{y(m.ci_high):.1f}" '
                f'stroke="#0969da" stroke-opacity=".35" stroke-width="6" stroke-linecap="round"/>'
            )
        label = f"{r.run_id} {r.started_at:%Y-%m-%d %H:%M} {metric}={_fmt(m.mean)} [{_fmt(m.ci_low)}, {_fmt(m.ci_high)}]"
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{y(m.mean or 0):.1f}" r="4" fill="#0969da"><title>{escape(label)}</title></circle>'
        )
        if len(pts) <= 12 or i in (0, len(pts) - 1):
            anchor = "start" if i == 0 and len(pts) > 1 else "end" if i == len(pts) - 1 and len(pts) > 1 else "middle"
            parts.append(f'<text x="{cx:.1f}" y="{height - 12}" text-anchor="{anchor}">{escape(r.run_id[:8])}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _runs_table(runs: list[RunRecord], metric: str) -> str:
    rows = []
    for r in reversed(runs):
        m = r.metrics.get(metric)
        prompt = f"{r.prompt.name}@{r.prompt.version}" if r.prompt else "-"
        rows.append(
            "<tr>"
            f"<td><code>{escape(r.run_id)}</code></td><td>{r.started_at:%Y-%m-%d %H:%M}</td>"
            f"<td>{escape(r.target_type)}</td><td>{escape(r.model or '-')}</td><td>{escape(prompt)}</td>"
            f"<td><code>{escape(r.dataset_name)}@{escape(r.dataset_hash[:8])}</code></td>"
            f'<td class="num">{_fmt(m.mean if m else None)}</td>'
            f'<td class="num">{_fmt(m.ci_low if m else None)} - {_fmt(m.ci_high if m else None)}</td>'
            f'<td class="num">{r.totals.items}</td><td class="num">{r.totals.errors}</td>'
            f'<td class="num">${r.totals.total_cost_usd:.4f}</td><td>{escape(", ".join(r.tags))}</td>'
            "</tr>"
        )
    return (
        "<table><tr><th>Run</th><th>Started (UTC)</th><th>Target</th><th>Model</th><th>Prompt</th><th>Dataset</th>"
        f"<th>{escape(metric)}</th><th>95% CI</th><th>Items</th><th>Errors</th><th>Cost</th><th>Tags</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _metrics_table(run: RunRecord) -> str:
    rows = []
    for name, m in run.metrics.items():
        star = " (primary)" if name == run.primary_metric else ""
        rows.append(
            f"<tr><td>{escape(name)}{star}</td><td class='num'>{_fmt(m.mean)}</td>"
            f"<td class='num'>{_fmt(m.ci_low)} - {_fmt(m.ci_high)}</td>"
            f"<td class='num'>{_fmt(m.pass_rate)}</td><td class='num'>{m.n}</td><td class='num'>{m.n_ungraded}</td></tr>"
        )
    t = run.totals
    return (
        "<table><tr><th>Metric</th><th>Mean</th><th>95% CI (bootstrap)</th><th>Pass rate</th><th>n</th>"
        "<th>Ungraded</th></tr>" + "".join(rows) + "</table>"
        f'<p class="muted">{t.items} items, {t.cached_items} from cache, {t.errors} errors, {t.refusals} refusals, '
        f"{t.retries} retries. Target tokens in/out: {t.target_input_tokens}/{t.target_output_tokens}; "
        f"judge tokens in/out: {t.judge_input_tokens}/{t.judge_output_tokens}; "
        f"estimated cost ${t.total_cost_usd:.4f}; wall time {t.wall_seconds:.2f}s.</p>"
    )


def _comparison(cmp: Comparison) -> str:
    status = '<span class="pill pass">GATE PASSED</span>' if cmp.gate_passed else '<span class="pill fail">GATE FAILED</span>'
    rows = []
    for m in cmp.metrics:
        mc = m.mcnemar
        mc_txt = f"b={mc.regressions} c={mc.fixes} p={mc.p_value:.4f}" if mc else "-"
        cls = "bad" if m.verdict == "regression" else "good" if m.verdict == "improvement" else ""
        rows.append(
            f"<tr><td>{escape(m.metric)}</td><td class='num'>{_fmt(m.baseline_mean)}</td>"
            f"<td class='num'>{_fmt(m.candidate_mean)}</td><td class='num {cls}'>{_fmt(m.delta, 4)}</td>"
            f"<td class='num'>{_fmt(m.ci_low, 4)} .. {_fmt(m.ci_high, 4)}</td><td class='num'>{_fmt(m.p_value, 4)}</td>"
            f"<td>{escape(mc_txt)}</td><td class='num'>{m.n_paired}</td>"
            f"<td><span class='pill {escape(m.verdict)}'>{escape(m.verdict)}</span></td></tr>"
        )
    warn = "".join(f"<li>{escape(w)}</li>" for w in cmp.warnings)
    reasons = "".join(f"<li>{escape(r)}</li>" for r in cmp.reasons)
    changed = [d for d in cmp.item_diffs if d.delta not in (None, 0.0) or d.baseline_outcome != d.candidate_outcome]
    diff_rows = []
    for d in changed[:200]:
        cls = "bad" if (d.delta or 0) < 0 else "good"
        diff_rows.append(
            f"<tr><td><code>{escape(d.item_id)}</code></td><td class='num'>{_fmt(d.baseline_score)}</td>"
            f"<td class='num'>{_fmt(d.candidate_score)}</td><td class='num {cls}'>{_fmt(d.delta)}</td>"
            f"<td>{escape(d.baseline_outcome)} / {escape(d.candidate_outcome)}</td>"
            f"<td><pre>{escape(d.baseline_text)}</pre></td><td><pre>{escape(d.candidate_text)}</pre></td></tr>"
        )
    diff_table = (
        "<table><tr><th>Item</th><th>Baseline</th><th>Candidate</th><th>Delta</th><th>Outcome</th>"
        "<th>Baseline output</th><th>Candidate output</th></tr>" + "".join(diff_rows) + "</table>"
        if diff_rows
        else '<p class="muted">No item changed score.</p>'
    )
    return (
        f"<h2>Regression check {status}</h2>"
        f'<p class="muted">Baseline <code>{escape(cmp.baseline_run)}</code> vs candidate '
        f"<code>{escape(cmp.candidate_run)}</code>; paired bootstrap (alpha={cmp.alpha}, "
        f"minimum meaningful drop={cmp.max_drop}).</p>"
        + (f"<ul class='bad'>{reasons}</ul>" if reasons else "")
        + (f"<ul class='muted'>{warn}</ul>" if warn else "")
        + "<table><tr><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Delta</th><th>95% CI</th><th>p</th>"
        "<th>McNemar</th><th>Pairs</th><th>Verdict</th></tr>" + "".join(rows) + "</table>"
        f"<h2>Per-item diffs ({len(changed)} changed, worst first)</h2>" + diff_table
    )


def render_report(
    suite: str, runs: list[RunRecord], *, comparison: Comparison | None = None, metric: str | None = None
) -> str:
    """``runs`` oldest -> newest; the last one is treated as the latest run."""
    if not runs:
        raise ValueError("no runs to report")
    latest = runs[-1]
    metric = metric or latest.primary_metric
    fake = any(r.target_type == "fake" for r in runs)
    banner = (
        '<div class="banner"><strong>Demo data.</strong> Some runs in this report used the deterministic '
        "<code>fake</code> target, which answers from the dataset's reference data with a configurable, "
        "synthetic degradation. These are not real model results.</div>"
        if fake
        else ""
    )
    prompt = f"{latest.prompt.name}@{latest.prompt.version} (sha {latest.prompt.sha256[:8]})" if latest.prompt else "-"
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>evalp report - {escape(suite)}</title><style>{CSS}</style></head><body>"
        f"<h1>Eval report: {escape(suite)}</h1>"
        f'<p class="muted">Generated {utcnow():%Y-%m-%d %H:%M} UTC by llm-eval-platform. {len(runs)} runs.</p>'
        + banner
        + f"<h2>{escape(metric)} over time (95% bootstrap CI)</h2>"
        + score_chart(runs, metric)
        + f"<h2>Latest run <code>{escape(latest.run_id)}</code></h2>"
        f'<p class="muted">Target {escape(latest.target_type)} / model {escape(latest.model or "-")} / prompt '
        f"{escape(prompt)} / dataset <code>{escape(latest.dataset_name)}@{escape(latest.dataset_hash[:12])}</code> "
        f"split {escape(str(latest.split))}</p>"
        + _metrics_table(latest)
        + (_comparison(comparison) if comparison else "")
        + "<h2>Run history</h2>"
        + _runs_table(runs, metric)
        + "</body></html>"
    )
