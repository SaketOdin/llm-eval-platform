"""Token cost accounting.

List prices in USD per million tokens (Anthropic first-party API). Keep this table
in sync with https://platform.claude.com/docs/en/about-claude/pricing; unknown
models are costed at 0 and flagged rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input: float
    output: float
    cache_read: float
    cache_write_multiplier: float = 1.25  # 5-minute ephemeral cache write


PRICES: dict[str, ModelPrice] = {
    "claude-opus-5-5": ModelPrice(input=4.00, output=20.00, cache_read=0.20),
    "claude-sonnet-5-5": ModelPrice(input=2.00, output=10.00, cache_read=0.10),
    # Prompts up to 100K tokens; cache-read price assumed at the usual 0.1x of input.
    "claude-haiku-5-5": ModelPrice(input=0.10, output=0.50, cache_read=0.01),
}

BATCH_DISCOUNT = 0.5


def is_priced(model: str | None) -> bool:
    return model is not None and model in PRICES


def cost_usd(
    model: str | None,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    batch: bool = False,
) -> float:
    """Cost of one call. ``input_tokens`` excludes cached tokens, matching the
    API's ``usage`` fields (cache reads/writes are reported separately)."""
    if model is None or model not in PRICES:
        return 0.0
    p = PRICES[model]
    total = (
        input_tokens * p.input
        + output_tokens * p.output
        + cache_read_tokens * p.cache_read
        + cache_write_tokens * p.input * p.cache_write_multiplier
    ) / 1_000_000
    return total * (BATCH_DISCOUNT if batch else 1.0)
