"""Pointwise LLM-as-judge grader."""

from __future__ import annotations

from typing import Any

from evalp.domain import EvalItem, GradeResult, TargetResponse, sha256_hex
from evalp.judges import Judge


class PointwiseJudgeGrader:
    """Scores the output 1-5 against a rubric; normalised to [0, 1] as
    (score - 1) / 4. Passes at ``pass_threshold`` (default 4 = "minor issues").
    Judge refusals / invalid outputs are *ungraded*, not zero."""

    def __init__(self, *, judge: Judge, rubric: str, pass_threshold: int = 4, name: str = "judge") -> None:
        self.judge = judge
        self.rubric = rubric
        self.pass_threshold = pass_threshold
        self.name = name

    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": "judge",
            "judge": self.judge.config(),
            "rubric_sha256": sha256_hex(self.rubric),
            "pass_threshold": self.pass_threshold,
        }

    async def grade(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        v = await self.judge.pointwise(self.rubric, item, response.text)
        acct: dict[str, Any] = {
            "cost_usd": v.cost_usd,
            "input_tokens": v.input_tokens,
            "output_tokens": v.output_tokens,
        }
        if v.score is None:
            return GradeResult(
                grader=self.name, score=None, details={"ungraded": v.outcome, "reasoning": v.reasoning}, **acct
            )
        return GradeResult(
            grader=self.name,
            score=(v.score - 1) / 4,
            passed=v.score >= self.pass_threshold,
            details={"raw_score": v.score, "reasoning": v.reasoning},
            **acct,
        )
