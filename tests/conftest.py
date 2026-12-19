from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from evalp.config import Settings
from evalp.datasets import Dataset, dataset_from_items
from evalp.domain import EvalItem, TargetResponse

ROOT = Path(__file__).resolve().parents[1]
SUITES = ROOT / "evals" / "suites"


def make_items(n: int = 20) -> list[EvalItem]:
    return [
        EvalItem(
            id=f"q{i:03d}",
            input={"question": f"What is fact number {i}?"},
            reference=f"Fact number {i} is the value {i * 7} units.",
            split="test",
            relevant_ids=[f"doc{i % 3}.md"],
            must_contain=[str(i * 7)],
        )
        for i in range(n)
    ]


@pytest.fixture
def items() -> list[EvalItem]:
    return make_items()


@pytest.fixture
def dataset(items: list[EvalItem]) -> Dataset:
    return dataset_from_items("unit", items)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        store_backend="memory",
        judge_provider="fake",
        suites_dir=str(SUITES),
        prompts_dir=str(ROOT / "evals" / "prompts"),
        retry_base_seconds=0.0,
        bootstrap_resamples=500,
        sqlite_path=str(tmp_path / "t.db"),
    )


def response(text: str = "", **kw: Any) -> TargetResponse:
    return TargetResponse(text=text, **kw)


# ---------------------------------------------------------------- fake Anthropic client


class _Obj:
    def __init__(self, **kw: Any) -> None:
        self.__dict__.update(kw)


def fake_message(
    text: str = "", *, stop_reason: str = "end_turn", model: str = "claude-opus-5-5", category: str | None = None
) -> Any:
    content = [_Obj(type="thinking", thinking=""), _Obj(type="text", text=text)] if text else []
    return _Obj(
        content=content,
        stop_reason=stop_reason,
        stop_details=_Obj(category=category, explanation="x") if stop_reason == "refusal" else None,
        model=model,
        usage=_Obj(input_tokens=100, output_tokens=50, cache_read_input_tokens=1000, cache_creation_input_tokens=0),
    )


class FakeMessages:
    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeAnthropic:
    """Duck-typed stand-in for ``AsyncAnthropic`` exposing ``beta.messages.create``."""

    def __init__(self, replies: list[Any]) -> None:
        self.beta = _Obj(messages=FakeMessages(replies))

    @property
    def calls(self) -> list[dict[str, Any]]:
        msgs: FakeMessages = self.beta.messages
        return msgs.calls

    async def close(self) -> None:
        return None
