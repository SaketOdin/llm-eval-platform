"""Graders: deterministic, reference-based, retrieval and LLM-as-judge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evalp.graders.base import Grader, grader_hash
from evalp.graders.deterministic import Contains, ExactMatch, JsonSchemaGrader, RegexMatch, TokenF1
from evalp.graders.judge import PointwiseJudgeGrader
from evalp.graders.retrieval import MRR, NDCG, HitAtK
from evalp.judges import Judge

__all__ = [
    "MRR",
    "NDCG",
    "Contains",
    "ExactMatch",
    "Grader",
    "HitAtK",
    "JsonSchemaGrader",
    "PointwiseJudgeGrader",
    "RegexMatch",
    "TokenF1",
    "build_grader",
    "grader_hash",
]

_SIMPLE: dict[str, type[Any]] = {
    "exact": ExactMatch,
    "regex": RegexMatch,
    "json_schema": JsonSchemaGrader,
    "token_f1": TokenF1,
    "contains": Contains,
    "hit_at_k": HitAtK,
    "mrr": MRR,
    "ndcg": NDCG,
}


def load_rubric(spec: dict[str, Any], base_dir: Path) -> str:
    if "rubric" in spec:
        return str(spec.pop("rubric"))
    if "rubric_file" in spec:
        return (base_dir / str(spec.pop("rubric_file"))).read_text(encoding="utf-8")
    raise ValueError("a judge grader needs 'rubric' or 'rubric_file'")


def build_grader(spec: dict[str, Any], judge: Judge, base_dir: Path) -> Grader:
    spec = dict(spec)
    kind = spec.pop("type", None)
    if kind in _SIMPLE:
        grader: Grader = _SIMPLE[kind](**spec)
        return grader
    if kind == "judge":
        rubric = load_rubric(spec, base_dir)
        return PointwiseJudgeGrader(judge=judge, rubric=rubric, **spec)
    raise ValueError(f"unknown grader type {kind!r}; expected one of {sorted([*_SIMPLE, 'judge'])}")
