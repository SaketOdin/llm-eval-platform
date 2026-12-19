"""Target port: the "system under test" adapter interface."""

from __future__ import annotations

from typing import Any, Protocol

from evalp.domain import EvalItem, PromptVersion, TargetResponse, canonical_json, sha256_hex


class TargetError(Exception):
    """Raised by a target when an item could not be produced. ``retryable``
    errors (timeouts, 429, 5xx) are retried by the runner with backoff."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class Target(Protocol):
    type: str
    model: str | None
    prompt: PromptVersion | None

    def config(self) -> dict[str, Any]:
        """Everything that can change outputs. Hashed into the result-cache key,
        so it must be deterministic and must NOT contain secrets."""
        ...

    async def invoke(self, item: EvalItem) -> TargetResponse: ...

    async def aclose(self) -> None: ...


def config_hash(target: Target) -> str:
    cfg = {"type": target.type, **target.config()}
    if target.prompt is not None:
        cfg["prompt_sha256"] = target.prompt.sha256
    return sha256_hex(canonical_json(cfg))


def item_context(item: EvalItem) -> dict[str, Any]:
    """Variables available to payload/prompt templates."""
    return {"id": item.id, "input": item.input, "metadata": item.metadata}
