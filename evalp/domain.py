"""Core domain models shared by every layer (no I/O in this module)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Outcome = Literal["ok", "refusal", "error"]


def canonical_json(value: Any) -> str:
    """Stable JSON encoding used for every content hash in the platform."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256_hex(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x1f")  # unit separator: ("ab","c") must not hash like ("a","bc")
    return h.hexdigest()


def utcnow() -> datetime:
    return datetime.now(UTC)


class EvalItem(BaseModel):
    """One test case. ``input`` is passed to the target; the remaining fields are
    used by graders (reference answers, relevant document ids, patterns...)."""

    id: str
    input: dict[str, Any]
    reference: str | None = None
    split: str | None = None
    relevant_ids: list[str] = Field(default_factory=list)
    # Optional graded relevance (doc id -> gain) for nDCG; defaults to binary relevance.
    relevance: dict[str, float] = Field(default_factory=dict)
    must_contain: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TargetResponse(BaseModel):
    """What the system under test returned for one item."""

    text: str = ""
    retrieved_ids: list[str] = Field(default_factory=list)
    outcome: Outcome = "ok"
    error: str | None = None
    model: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    raw: dict[str, Any] = Field(default_factory=dict)


class GradeResult(BaseModel):
    """A grader's verdict. ``score`` is in [0, 1]; ``None`` means "could not be
    graded" (e.g. the judge refused) and is excluded from aggregation."""

    grader: str
    score: float | None
    passed: bool | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


class ItemResult(BaseModel):
    run_id: str
    item_id: str
    response: TargetResponse
    grades: dict[str, GradeResult]
    cached: bool = False
    attempts: int = 1

    def score(self, metric: str) -> float | None:
        g = self.grades.get(metric)
        return None if g is None else g.score


class MetricSummary(BaseModel):
    mean: float | None
    ci_low: float | None
    ci_high: float | None
    n: int
    n_ungraded: int = 0
    pass_rate: float | None = None


class RunTotals(BaseModel):
    items: int = 0
    errors: int = 0
    refusals: int = 0
    cached_items: int = 0
    target_input_tokens: int = 0
    target_output_tokens: int = 0
    target_cost_usd: float = 0.0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    judge_cost_usd: float = 0.0
    retries: int = 0
    wall_seconds: float = 0.0

    @property
    def total_cost_usd(self) -> float:
        return self.target_cost_usd + self.judge_cost_usd


class PromptVersion(BaseModel):
    name: str
    version: str
    template: str
    sha256: str


RunStatus = Literal["running", "completed", "failed"]


class RunRecord(BaseModel):
    """Everything needed to reproduce and audit a run: dataset version, target
    config, prompt version, model and params."""

    run_id: str
    suite: str
    dataset_name: str
    dataset_hash: str
    split: str | None
    target_type: str
    target_config: dict[str, Any]
    target_config_hash: str
    prompt: PromptVersion | None = None
    model: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    judge: dict[str, Any] = Field(default_factory=dict)
    primary_metric: str
    graders: list[str] = Field(default_factory=list)
    status: RunStatus = "running"
    error: str | None = None
    tags: list[str] = Field(default_factory=list)
    git_sha: str | None = None
    started_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None
    metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    totals: RunTotals = Field(default_factory=RunTotals)


class RunBundle(BaseModel):
    """A run plus its per-item results: the portable unit used for baselines
    committed to git (CI databases are ephemeral)."""

    run: RunRecord
    items: list[ItemResult]
