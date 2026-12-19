"""Deterministic fake target for tests, CI and demos (no network, no API key).

It answers from each item's reference data and can be told to misbehave in a
controlled, reproducible way:

* ``degrade``      - fraction of items that get a worse answer (picked by hashing
  ``seed`` + item id, so the same items degrade on every machine).
* ``noise``        - fraction of items answered with a lossy paraphrase (every
  third word dropped): partial credit, so scores have realistic variance.
* ``fail_first``   - raise a retryable error on the first N attempts per item
  (exercises the runner's retry/backoff path).
* ``refuse_tag``   - items carrying this tag come back as refusals.

Everything this target produces is synthetic; reports built from it say so.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any

from evalp.domain import EvalItem, PromptVersion, TargetResponse, sha256_hex
from evalp.targets.base import TargetError

DEGRADED_ANSWER = "I'm not sure, please check the documentation."
DISTRACTORS = ("faq.md", "release_notes.md", "glossary.md")


class FakeTarget:
    type = "fake"

    def __init__(
        self,
        *,
        degrade: float = 0.0,
        noise: float = 0.0,
        seed: int = 0,
        fail_first: int = 0,
        refuse_tag: str | None = None,
        latency_ms: float = 0.0,
        model: str = "fake-model",
        prompt: PromptVersion | None = None,
    ) -> None:
        if not (0.0 <= degrade <= 1.0 and 0.0 <= noise <= 1.0):
            raise ValueError("degrade and noise must be in [0, 1]")
        self.degrade = degrade
        self.noise = noise
        self.seed = seed
        self.fail_first = fail_first
        self.refuse_tag = refuse_tag
        self.latency_ms = latency_ms
        self.model: str | None = model
        self.prompt = prompt
        self.calls: defaultdict[str, int] = defaultdict(int)

    def config(self) -> dict[str, Any]:
        return {
            "degrade": self.degrade,
            "noise": self.noise,
            "seed": self.seed,
            "refuse_tag": self.refuse_tag,
            "model": self.model,
        }

    def _bucket(self, kind: str, item_id: str) -> float:
        return int(sha256_hex(kind, str(self.seed), item_id)[:8], 16) / 0xFFFFFFFF

    def is_degraded(self, item_id: str) -> bool:
        return self._bucket("degrade", item_id) < self.degrade

    def is_noisy(self, item_id: str) -> bool:
        return self._bucket("noise", item_id) < self.noise

    async def invoke(self, item: EvalItem) -> TargetResponse:
        self.calls[item.id] += 1
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        if self.calls[item.id] <= self.fail_first:
            raise TargetError("simulated transient failure", retryable=True)
        if self.refuse_tag and self.refuse_tag in item.tags:
            return TargetResponse(outcome="refusal", model=self.model, latency_ms=self.latency_ms)

        answer = item.reference or ""
        retrieved = list(item.relevant_ids) + [d for d in DISTRACTORS if d not in item.relevant_ids]
        if self.is_noisy(item.id):
            answer = " ".join(tok for i, tok in enumerate(answer.split()) if i % 3 != 2)
        if self.is_degraded(item.id):
            answer = DEGRADED_ANSWER
            # Push relevant documents to the bottom of the ranking.
            retrieved = [d for d in retrieved if d not in item.relevant_ids] + list(item.relevant_ids)
        in_tok = max(1, len(str(item.input)) // 4)
        out_tok = max(1, len(answer) // 4)
        return TargetResponse(
            text=answer,
            retrieved_ids=retrieved[:5],
            model=self.model,
            latency_ms=self.latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    async def aclose(self) -> None:
        return None
