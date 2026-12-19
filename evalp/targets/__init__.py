"""System-under-test adapters."""

from __future__ import annotations

from typing import Any

from evalp.config import Settings
from evalp.prompts import PromptRegistry
from evalp.targets.base import Target, TargetError, config_hash
from evalp.targets.fake import FakeTarget
from evalp.targets.http import HttpTarget

__all__ = ["FakeTarget", "HttpTarget", "Target", "TargetError", "build_target", "config_hash"]


def build_target(spec: dict[str, Any], prompts: PromptRegistry, settings: Settings) -> Target:
    """Build a target from a suite's ``[target]`` table."""
    spec = dict(spec)
    kind = spec.pop("type", None)
    prompt_ref = spec.pop("prompt", None)
    prompt = prompts.get(prompt_ref) if prompt_ref else None
    if kind == "fake":
        return FakeTarget(prompt=prompt, **spec)
    if kind == "http":
        return HttpTarget(prompt=prompt, **spec)
    if kind == "claude":
        from evalp.targets.claude import ClaudeTarget

        if prompt is None:
            raise ValueError("a claude target needs a 'prompt' (e.g. 'rag_answer@v1')")
        return ClaudeTarget(
            prompt=prompt,
            model=spec.pop("model", settings.target_model),
            effort=spec.pop("effort", settings.target_effort),
            max_tokens=spec.pop("max_tokens", settings.target_max_tokens),
            **spec,
        )
    raise ValueError(f"unknown target type {kind!r} (expected fake, http or claude)")
