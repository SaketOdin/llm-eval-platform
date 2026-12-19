from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalp.datasets import DatasetError, assigned_split, load_dataset
from evalp.domain import EvalItem
from evalp.prompts import PromptError, PromptRegistry, render, split_prompt
from evalp.suite import apply_overrides, load_suite
from tests.conftest import ROOT, SUITES


def _write(path: Path, rows: list[dict[str, object]], indent: int | None = None) -> Path:
    path.write_text("\n".join(json.dumps(r, indent=None) for r in rows) + "\n", encoding="utf-8")
    return path


ROWS: list[dict[str, object]] = [
    {"id": "a", "input": {"q": "1"}, "reference": "x", "split": "test"},
    {"id": "b", "input": {"q": "2"}, "reference": "y"},
]


def test_hash_ignores_order_and_formatting(tmp_path: Path) -> None:
    d1 = load_dataset(_write(tmp_path / "one.jsonl", ROWS))
    reordered = [dict(reversed(list(r.items()))) for r in reversed(ROWS)]
    p2 = tmp_path / "two.jsonl"
    p2.write_text("\n\n".join(json.dumps(r, indent=None, separators=(" , ", " : ")) for r in reordered), encoding="utf-8")
    d2 = load_dataset(p2)
    assert d1.content_hash == d2.content_hash
    assert d1.version.startswith("one@")


def test_hash_changes_when_content_changes(tmp_path: Path) -> None:
    d1 = load_dataset(_write(tmp_path / "a.jsonl", ROWS))
    changed = [ROWS[0], {**ROWS[1], "reference": "z"}]
    d2 = load_dataset(_write(tmp_path / "b.jsonl", changed))
    assert d1.content_hash != d2.content_hash


def test_invalid_and_duplicate_rows_point_at_line(tmp_path: Path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text('{"id": "a", "input": {}}\n{"id": "a", "input": {}}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match=":2: duplicate"):
        load_dataset(p)
    p.write_text('{"id": "a"}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match=":1: invalid"):
        load_dataset(p)
    p.write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(p)


def test_splits_explicit_and_hash_assigned(tmp_path: Path) -> None:
    rows = [{"id": f"i{n}", "input": {}} for n in range(1000)]
    d = load_dataset(_write(tmp_path / "s.jsonl", rows))
    counts = d.split_counts(holdout=0.2)
    assert 150 < counts["test"] < 250 and counts["test"] + counts["dev"] == 1000
    # Stable: same id -> same split, regardless of dataset.
    assert assigned_split(EvalItem(id="i7", input={})) == assigned_split(EvalItem(id="i7", input={}))
    assert assigned_split(EvalItem(id="i7", input={}, split="train")) == "train"
    assert len(d.split("all")) == 1000 and len(d.split(None)) == 1000


def test_repo_datasets_are_valid() -> None:
    rag = load_dataset(ROOT / "evals" / "datasets" / "rag_qa.jsonl")
    assert rag.split_counts() == {"test": 30, "dev": 10}
    assert len(load_dataset(ROOT / "evals" / "datasets" / "invoice_extraction.jsonl").items) == 10


def test_prompt_registry_and_rendering() -> None:
    reg = PromptRegistry(ROOT / "evals" / "prompts")
    p = reg.get("rag_answer@v1")
    assert p.name == "rag_answer" and p.version == "v1" and len(p.sha256) == 64
    assert reg.versions("rag_answer") == ["v1", "v2"]
    parts = split_prompt(p.template)
    assert "Leave Policy" in parts.system and "{{input.question}}" in parts.user
    with pytest.raises(PromptError):
        reg.get("../../etc/passwd@v1")
    with pytest.raises(PromptError):
        reg.get("rag_answer")
    with pytest.raises(PromptError):
        reg.get("rag_answer@v99")


def test_render_missing_variable_is_an_error() -> None:
    assert render("Q: {{ input.q }}", {"input": {"q": "hi"}}) == "Q: hi"
    with pytest.raises(PromptError):
        render("{{input.nope}}", {"input": {}})


def test_split_prompt_requires_user_section() -> None:
    with pytest.raises(PromptError):
        split_prompt("### system\nonly system")


def test_suites_load_and_overrides() -> None:
    for path in SUITES.glob("*.toml"):
        load_suite(path)
    s = load_suite(SUITES / "rag_ci.toml", ["target.degrade=0.25", "split=dev", "target.model=m"])
    assert s.target["degrade"] == 0.25 and s.split == "dev" and s.target["model"] == "m"
    assert s.gate_metrics() == ["token_f1", "hit@1", "judge"]
    assert s.dataset_path().exists()
    with pytest.raises(ValueError):
        apply_overrides({}, ["novalue"])


def test_suite_primary_metric_must_exist(tmp_path: Path) -> None:
    p = tmp_path / "s.toml"
    p.write_text('name="x"\ndataset="d.jsonl"\nprimary_metric="nope"\n[target]\ntype="fake"\n[[graders]]\ntype="exact"\n')
    with pytest.raises(ValueError, match="primary_metric"):
        load_suite(p)
