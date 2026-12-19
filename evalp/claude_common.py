"""Shared helpers for code that calls the Claude API.

Request conventions used everywhere in this project (docs/ARCHITECTURE.md section 6):
adaptive thinking, ``output_config.effort``, no sampling parameters, no prefill,
no forced ``tool_choice``, server-side refusal fallback on the beta endpoint, and
``stop_reason`` checked before any content is read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evalp.pricing import cost_usd
from evalp.targets.base import TargetError

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int

    def cost(self, model: str | None, *, batch: bool = False) -> float:
        return cost_usd(
            model,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens,
            batch=batch,
        )


def read_usage(message: Any) -> Usage:
    u = getattr(message, "usage", None)
    if u is None:
        return Usage(0, 0, 0, 0)
    return Usage(
        input_tokens=int(getattr(u, "input_tokens", 0) or 0),
        output_tokens=int(getattr(u, "output_tokens", 0) or 0),
        cache_read_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
        cache_write_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
    )


def first_text(message: Any) -> str:
    return "".join(b.text for b in message.content if getattr(b, "type", None) == "text")


def refusal_category(message: Any) -> str | None:
    details = getattr(message, "stop_details", None)
    return getattr(details, "category", None) if details is not None else None


def to_target_error(exc: Exception) -> TargetError:
    """Map SDK exceptions (most specific first) to retryable / fatal errors.
    The SDK already retries 2x internally; these are what's left after that."""
    import anthropic  # lazy: offline runs (fake target/judge) never load the SDK

    if isinstance(exc, anthropic.RateLimitError):
        return TargetError(f"rate limited: {exc}", retryable=True)
    if isinstance(exc, anthropic.BadRequestError | anthropic.AuthenticationError):
        return TargetError(f"request rejected: {exc}", retryable=False)
    if isinstance(exc, anthropic.APIStatusError):
        return TargetError(f"API error {exc.status_code}: {exc}", retryable=exc.status_code >= 500)
    if isinstance(exc, anthropic.APIConnectionError):
        return TargetError(f"connection error: {exc}", retryable=True)
    return TargetError(str(exc))
