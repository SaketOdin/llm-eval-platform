"""Retrieval metrics over the target's ranked ``retrieved_ids``.

Relevance comes from the item's ``relevance`` map (graded gains, used by nDCG)
or, if absent, binary relevance from ``relevant_ids``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from evalp.domain import EvalItem, GradeResult, TargetResponse
from evalp.graders.base import SyncGrader


def hit_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str], k: int | None = None) -> float:
    for rank, doc in enumerate(retrieved[:k] if k else retrieved, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def dcg(gains: Sequence[float]) -> float:
    """Discounted cumulative gain with the classic rel_i / log2(i + 1) form."""
    return math.fsum(g / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at_k(retrieved: Sequence[str], relevance: dict[str, float], k: int) -> float:
    gains = [relevance.get(doc, 0.0) for doc in retrieved[:k]]
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return 0.0 if idcg == 0 else dcg(gains) / idcg


def _relevance(item: EvalItem) -> dict[str, float]:
    if item.relevance:
        return {k: v for k, v in item.relevance.items() if v > 0}
    return dict.fromkeys(item.relevant_ids, 1.0)


class HitAtK(SyncGrader):
    def __init__(self, *, k: int = 3, name: str | None = None) -> None:
        self.k = k
        self.name = name or f"hit@{k}"

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "type": "hit_at_k", "k": self.k}

    def evaluate(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        rel = _relevance(item)
        if not rel:
            return self.ungraded("item has no relevant_ids")
        return self.result(hit_at_k(response.retrieved_ids, set(rel), self.k))


class MRR(SyncGrader):
    def __init__(self, *, k: int | None = None, name: str | None = None) -> None:
        self.k = k
        self.name = name or (f"mrr@{k}" if k else "mrr")

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "type": "mrr", "k": self.k}

    def evaluate(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        rel = _relevance(item)
        if not rel:
            return self.ungraded("item has no relevant_ids")
        rr = reciprocal_rank(response.retrieved_ids, set(rel), self.k)
        return self.result(rr, passed=rr > 0)


class NDCG(SyncGrader):
    def __init__(self, *, k: int = 5, name: str | None = None) -> None:
        self.k = k
        self.name = name or f"ndcg@{k}"

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "type": "ndcg", "k": self.k}

    def evaluate(self, item: EvalItem, response: TargetResponse) -> GradeResult:
        rel = _relevance(item)
        if not rel:
            return self.ungraded("item has no relevant_ids")
        score = ndcg_at_k(response.retrieved_ids, rel, self.k)
        return self.result(score, passed=score >= 0.5)
