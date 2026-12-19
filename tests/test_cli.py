from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalp.cli import main
from tests.conftest import ROOT, SUITES

RAG = str(SUITES / "rag_ci.toml")


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("EVALP_PROMPTS_DIR", str(ROOT / "evals" / "prompts"))
    monkeypatch.setenv("EVALP_BOOTSTRAP_RESAMPLES", "500")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)


def test_run_export_compare_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = str(tmp_path / "e.db")
    base = tmp_path / "base.json"
    assert main(["--db", db, "run", RAG, "--export", str(base)]) == 0
    out = capsys.readouterr().out
    assert "suite=rag-ci" in out and "*token_f1" in out
    bundle = json.loads(base.read_text())
    assert len(bundle["items"]) == 30

    assert main(["--db", db, "run", RAG, "--set", "target.degrade=0.3", "--tag", "exp"]) == 0
    capsys.readouterr()
    cand = tmp_path / "cand.json"
    runs = []
    assert main(["--db", db, "runs", "--suite", "rag-ci"]) == 0
    runs = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    assert len(runs) == 2
    assert main(["--db", db, "export", runs[0], "--out", str(cand)]) == 0
    assert main(["--db", db, "compare", str(base), str(cand), "--suite", RAG, "--fail-on-regression"]) == 1
    assert "GATE FAILED" in capsys.readouterr().out
    assert main(["--db", db, "compare", str(base), runs[1], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["gate_passed"] is True

    report = tmp_path / "r.html"
    assert main(["--db", db, "report", "--suite", "rag-ci", "--out", str(report)]) == 0
    assert "GATE FAILED" in report.read_text(encoding="utf-8")
    assert main(["--db", db, "baseline", "rag-ci", runs[1]]) == 0


def test_gate_exit_codes_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = str(tmp_path / "g.db")
    base = tmp_path / "base.json"
    main(["--db", db, "run", RAG, "--export", str(base)])
    summary = tmp_path / "summary.md"
    assert main(["--db", db, "gate", RAG, "--baseline", str(base), "--summary-md", str(summary)]) == 0
    assert "GATE PASSED" in capsys.readouterr().out
    report = tmp_path / "gate.html"
    rc = main(["--db", db, "gate", RAG, "--baseline", str(base), "--set", "target.degrade=0.3",
               "--summary-md", str(summary), "--report", str(report)])
    assert rc == 1
    md = summary.read_text(encoding="utf-8")
    assert "Eval gate: passed" in md and "Eval gate: FAILED" in md and "| token_f1 |" in md
    assert report.exists()


def test_committed_baseline_gate_passes(tmp_path: Path) -> None:
    """The exact command CI runs."""
    baseline = ROOT / "evals" / "baselines" / "rag_ci.json"
    assert baseline.exists(), "run `make baseline` to create the committed baseline"
    assert main(["--db", str(tmp_path / "ci.db"), "gate", RAG, "--baseline", str(baseline)]) == 0


def test_calibrate_dataset_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    labels = str(ROOT / "evals" / "datasets" / "judge_labels.jsonl")
    rubric = str(ROOT / "evals" / "rubrics" / "rag_correctness.md")
    assert main(["--db", str(tmp_path / "c.db"), "calibrate", labels, "--rubric", rubric, "--judge", "fake"]) == 0
    assert "cohen_kappa=" in capsys.readouterr().out
    assert main(["--db", str(tmp_path / "c.db"), "calibrate", labels, "--rubric", rubric, "--min-kappa", "1.01"]) == 1
    assert main(["dataset", str(ROOT / "evals" / "datasets" / "rag_qa.jsonl")]) == 0
    assert "test: 30" in capsys.readouterr().out
    assert main(["--db", str(tmp_path / "c.db"), "export", "nope", "--out", str(tmp_path / "x.json")]) == 2
    assert main(["--db", str(tmp_path / "c.db"), "run", str(tmp_path / "missing.toml")]) == 2


def test_pairwise_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = str(tmp_path / "p.db")
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    main(["--db", db, "run", RAG, "--export", str(a)])
    main(["--db", db, "run", RAG, "--set", "target.degrade=0.3", "--export", str(b)])
    capsys.readouterr()
    assert main(["--db", db, "pairwise", str(a), str(b), "--suite", RAG]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["baseline_wins"] > 0 and summary["candidate_wins"] == 0
