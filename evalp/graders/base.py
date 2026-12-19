"""Grader port."""

from __future__ import annotations

from typing import Any, Protocol

from evalp.domain import EvalItem, GradeResult, TargetResponse, canonical_json, sha256_hex


class Grader(Protocol):
    name: str

    def config(self) -> dict[str, Any]: ...

    async def grade(self, item: EvalItem, response: TargetResponse) -> GradeResult: ...


class SyncGrader:
    """Base for cheap deterministic graders: implement :meth:`evaluate`."""

    name: str = "grader"

    def config(self) -> dict[str, Any]:
        return {"name": self.name}

    def evaluate(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        raise NotImplementedError

    async def grade(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        return self.evaluate(item, response)

    def result(self, score: float | None, passed: bool | None = None, **details: Any) -> GradeResult:
        if passed is None and score is not None:
            passed = score >= 1.0
        return GradeResult(grader=self.name, score=score, passed=passed, details=details)

    def ungraded(self, reason: str) -> GradeResult:
        return GradeResult(grader=self.name, score=None, passed=None, details={"ungraded": reason})


def grader_hash(grader: Grader) -> str:
    return sha256_hex(canonical_json(grader.config()))
