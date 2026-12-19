"""Direct Claude target: evaluate a prompt version + model + params.

The system prompt comes from the prompt registry and is prompt-cached; the user
turn is rendered per item. Refusals are recorded as their own outcome (not as an
error and not as a wrong answer) so a safety-classifier change is visible in the
report instead of silently lowering accuracy.
"""

from __future__ import annotations

import time
from typing import Any

import anthropic

from evalp.claude_common import (
    FALLBACK_BETA,
    first_text,
    read_usage,
    refusal_category,
    to_target_error,
)
from evalp.config import Effort
from evalp.domain import EvalItem, PromptVersion, TargetResponse
from evalp.prompts import render, split_prompt
from evalp.targets.base import item_context


def build_request(
    *, model: str, effort: Effort, max_tokens: int, prompt: PromptVersion, item: EvalItem
) -> dict[str, Any]:
    """Messages API params shared by the live target and the Batches path."""
    parts = split_prompt(prompt.template)
    params: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort},
        "messages": [{"role": "user", "content": render(parts.user, item_context(item))}],
    }
    if parts.system:
        params["system"] = [
            {"type": "text", "text": parts.system, "cache_control": {"type": "ephemeral"}}
        ]
    return params


class ClaudeTarget:
    type = "claude"

    def __init__(
        self,
        *,
        prompt: PromptVersion,
        model: str = "claude-opus-5-5",
        effort: Effort = "medium",
        max_tokens: int = 16000,
        client: Any | None = None,
    ) -> None:
        self.prompt: PromptVersion | None = prompt
        self._prompt = prompt
        self.model: str | None = model
        self._model = model
        self.effort = effort
        self.max_tokens = max_tokens
        # Zero-arg client: ANTHROPIC_API_KEY or an `ant auth login` profile.
        self._client = client if client is not None else anthropic.AsyncAnthropic()

    def config(self) -> dict[str, Any]:
        return {"model": self._model, "effort": self.effort, "max_tokens": self.max_tokens}

    async def invoke(self, item: EvalItem) -> TargetResponse:
        params = build_request(
            model=self._model,
            effort=self.effort,
            max_tokens=self.max_tokens,
            prompt=self._prompt,
            item=item,
        )
        start = time.perf_counter()
        try:
            message = await self._client.beta.messages.create(
                **params,
                # On a policy decline the API re-runs the request on a fallback model.
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.APIError as exc:
            raise to_target_error(exc) from exc
        latency = (time.perf_counter() - start) * 1000
        usage = read_usage(message)
        served_by = getattr(message, "model", self._model)
        common: dict[str, Any] = {
            "model": served_by,
            "latency_ms": latency,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_read_tokens": usage.cache_read_tokens,
            "cache_write_tokens": usage.cache_write_tokens,
            "cost_usd": usage.cost(served_by),
        }
        # Check stop_reason before reading content.
        if message.stop_reason == "refusal":
            return TargetResponse(
                outcome="refusal", raw={"refusal_category": refusal_category(message)}, **common
            )
        return TargetResponse(
            text=first_text(message), raw={"stop_reason": message.stop_reason}, **common
        )

    async def aclose(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            await close()
