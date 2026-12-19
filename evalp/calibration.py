"""Judge calibration: does the LLM judge agree with humans?

A labelled file holds items plus a candidate ``output`` and a human pass/fail
label. The judge grades each output; we report raw agreement, Cohen's kappa
(agreement corrected for chance) and the confusion matrix. Rule of thumb used in
the docs: kappa >= 0.6 ("substantial") before a judge metric may gate a PR.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from pydantic import BaseModel

from evalp.domain import EvalItem
from evalp.judges import Judge, PointwiseVerdict
from evalp.stats import cohen_kappa


class LabeledExample(BaseModel):
    item: EvalItem
    output: str
    human_pass: bool


class CalibrationReport(BaseModel):
    judge: dict[str, object]
    n: int
    n_failed: int
    agreement: float | None
    kappa: float | None
    confusion: dict[str, int]  # keys: "judge_pass/human_pass" etc.
    disagreements: list[str]
    cost_usd: float


def load_labels(path: str | Path) -> list[LabeledExample]:
    out: list[LabeledExample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        output = row.pop("output")
        human = row.pop("human_pass")
        out.append(LabeledExample(item=EvalItem.model_validate(row), output=output, human_pass=human))
    return out


async def calibrate(
    judge: Judge, rubric: str, examples: list[LabeledExample], *, pass_threshold: int = 4, concurrency: int = 8
) -> CalibrationReport:
    sem = asyncio.Semaphore(concurrency)

    async def one(ex: LabeledExample) -> PointwiseVerdict:
        async with sem:
            return await judge.pointwise(rubric, ex.item, ex.output)

    verdicts = await asyncio.gather(*(one(e) for e in examples))
    judge_labels: list[bool] = []
    human_labels: list[bool] = []
    disagreements: list[str] = []
    confusion = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for ex, v in zip(examples, verdicts, strict=True):
        if v.score is None:
            continue
        jp = v.score >= pass_threshold
        judge_labels.append(jp)
        human_labels.append(ex.human_pass)
        key = ("t" if jp == ex.human_pass else "f") + ("p" if jp else "n")
        confusion[key] += 1
        if jp != ex.human_pass:
            disagreements.append(ex.item.id)
    n = len(judge_labels)
    return CalibrationReport(
        judge=judge.config(),
        n=n,
        n_failed=len(examples) - n,
        agreement=(sum(a == b for a, b in zip(judge_labels, human_labels, strict=True)) / n) if n else None,
        kappa=cohen_kappa(judge_labels, human_labels) if n else None,
        confusion=confusion,
        disagreements=disagreements,
        cost_usd=sum(v.cost_usd for v in verdicts),
    )
