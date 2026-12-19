"""Deterministic graders: exact match, regex, JSON schema, token F1, contains."""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft202012Validator

from evalp.domain import EvalItem, GradeResult, TargetResponse
from evalp.graders.base import SyncGrader
from evalp.text import normalize_answer, token_f1

__all__ = ["Contains", "ExactMatch", "JsonSchemaGrader", "RegexMatch", "TokenF1", "normalize_answer", "token_f1"]

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


class ExactMatch(SyncGrader):
    def __init__(self, *, normalize: bool = True, name: str = "exact") -> None:
        self.normalize = normalize
        self.name = name

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "type": "exact", "normalize": self.normalize}

    def evaluate(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        if item.reference is None:
            return self.ungraded("item has no reference")
        a, b = response.text, item.reference
        if self.normalize:
            a, b = normalize_answer(a), normalize_answer(b)
        else:
            a, b = a.strip(), b.strip()
        return self.result(1.0 if a == b else 0.0)


class RegexMatch(SyncGrader):
    """Passes if the output matches ``pattern`` (or the item's
    ``metadata.pattern`` when no suite-level pattern is configured)."""

    def __init__(self, *, pattern: str | None = None, ignore_case: bool = True, name: str = "regex") -> None:
        self.pattern = pattern
        self.ignore_case = ignore_case
        self.name = name
        flags = re.IGNORECASE if ignore_case else 0
        self._compiled = re.compile(pattern, flags) if pattern else None
        self._flags = flags

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "type": "regex", "pattern": self.pattern, "ignore_case": self.ignore_case}

    def evaluate(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        compiled = self._compiled
        if compiled is None:
            pat = item.metadata.get("pattern")
            if not pat:
                return self.ungraded("no pattern configured")
            compiled = re.compile(str(pat), self._flags)
        return self.result(1.0 if compiled.search(response.text) else 0.0, pattern=compiled.pattern)


def parse_json_output(text: str) -> Any:
    stripped = text.strip()
    fenced = _FENCE.match(stripped)
    if fenced:
        stripped = fenced.group(1)
    return json.loads(stripped)


class JsonSchemaGrader(SyncGrader):
    """Output must be valid JSON that conforms to ``schema`` (JSON Schema 2020-12).
    The schema may also come from ``metadata.schema`` per item."""

    def __init__(self, *, schema: dict[str, Any] | None = None, name: str = "json_schema") -> None:
        if schema is not None:
            Draft202012Validator.check_schema(schema)
        self.schema = schema
        self.name = name

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "type": "json_schema", "schema": self.schema}

    def evaluate(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        schema = self.schema or item.metadata.get("schema")
        if not isinstance(schema, dict):
            return self.ungraded("no schema configured")
        try:
            data = parse_json_output(response.text)
        except ValueError as exc:
            return self.result(0.0, error=f"invalid JSON: {exc}")
        errors = sorted(Draft202012Validator(schema).iter_errors(data), key=lambda e: list(e.path))
        if errors:
            return self.result(0.0, errors=[f"{'/'.join(map(str, e.path)) or '$'}: {e.message}" for e in errors[:5]])
        return self.result(1.0)


class TokenF1(SyncGrader):
    """SQuAD-style token-overlap F1 against ``reference``; ``pass_threshold`` turns
    the continuous score into a pass/fail for McNemar."""

    def __init__(self, *, pass_threshold: float = 0.5, name: str = "token_f1") -> None:
        self.pass_threshold = pass_threshold
        self.name = name

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "type": "token_f1", "pass_threshold": self.pass_threshold}

    def evaluate(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        if item.reference is None:
            return self.ungraded("item has no reference")
        score = token_f1(response.text, item.reference)
        return self.result(score, passed=score >= self.pass_threshold)


class Contains(SyncGrader):
    """Fraction of the item's ``must_contain`` strings present in the output
    (case-insensitive). Passes only if all are present (``mode='all'``) or at
    least one is (``mode='any'``)."""

    def __init__(self, *, mode: str = "all", name: str = "contains") -> None:
        if mode not in ("all", "any"):
            raise ValueError("mode must be 'all' or 'any'")
        self.mode = mode
        self.name = name

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "type": "contains", "mode": self.mode}

    def evaluate(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        if not item.must_contain:
            return self.ungraded("item has no must_contain")
        text = response.text.lower()
        found = [s for s in item.must_contain if s.lower() in text]
        frac = len(found) / len(item.must_contain)
        passed = bool(found) if self.mode == "any" else len(found) == len(item.must_contain)
        score = (1.0 if passed else 0.0) if self.mode == "any" else frac
        missing = [s for s in item.must_contain if s not in found]
        return self.result(score, passed=passed, missing=missing)
