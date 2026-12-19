"""Eval suite definitions (TOML).

A suite binds a dataset + split, a target, a list of graders, a primary metric
and a regression gate. ``--set key.path=value`` overrides any field from the CLI
or API (e.g. ``--set target.degrade=0.3`` or ``--set target.model=claude-sonnet-5-5``).
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, PrivateAttr


class GateSpec(BaseModel):
    alpha: float = 0.05
    # Minimum drop that matters. Significant-but-tiny drops (e.g. -0.3pt on 5k
    # items) do not fail the gate; big-but-noisy drops do not either.
    max_drop: float = 0.02
    min_score: float | None = None
    metrics: list[str] | None = None  # default: [primary_metric]


class SuiteSpec(BaseModel):
    name: str
    description: str = ""
    dataset: str
    split: str | None = "test"
    primary_metric: str
    target: dict[str, Any]
    graders: list[dict[str, Any]]
    judge: dict[str, Any] = Field(default_factory=dict)
    gate: GateSpec = Field(default_factory=GateSpec)
    concurrency: int | None = None
    pairwise_rubric: str | None = None

    _base_dir: Path = PrivateAttr(default=Path("."))

    @property
    def base_dir(self) -> Path:
        return self._base_dir

    def dataset_path(self) -> Path:
        p = Path(self.dataset)
        return p if p.is_absolute() else (self._base_dir / p).resolve()

    def gate_metrics(self) -> list[str]:
        return self.gate.metrics or [self.primary_metric]


def parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    for ov in overrides:
        key, sep, raw = ov.partition("=")
        if not sep or not key:
            raise ValueError(f"override must look like key.path=value, got {ov!r}")
        node = data
        parts = key.strip().split(".")
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError(f"cannot set {key!r}: {part!r} is not a table")
            node = child
        node[parts[-1]] = parse_value(raw.strip())
    return data


def load_suite(path: str | Path, overrides: list[str] | None = None) -> SuiteSpec:
    p = Path(path)
    data = tomllib.loads(p.read_text(encoding="utf-8"))
    data = apply_overrides(data, overrides or [])
    spec = SuiteSpec.model_validate(data)
    spec._base_dir = p.resolve().parent
    names = [g.get("name") or g.get("type") for g in spec.graders]
    if spec.primary_metric not in _metric_names(spec.graders):
        raise ValueError(f"primary_metric {spec.primary_metric!r} is not produced by any grader ({names})")
    return spec


def _metric_names(graders: list[dict[str, Any]]) -> set[str]:
    """Best-effort grader names without instantiating graders (for validation)."""
    out: set[str] = set()
    for g in graders:
        if g.get("name"):
            out.add(str(g["name"]))
            continue
        kind = g.get("type")
        if kind == "hit_at_k":
            out.add(f"hit@{g.get('k', 3)}")
        elif kind == "ndcg":
            out.add(f"ndcg@{g.get('k', 5)}")
        elif kind == "mrr":
            out.add(f"mrr@{g['k']}" if g.get("k") else "mrr")
        elif kind == "judge":
            out.add("judge")
        else:
            out.add(str(kind))
    return out
