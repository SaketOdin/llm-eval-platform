"""Judge reliability: structured output, position swap, refusals, request shape."""

from __future__ import annotations

import json
from typing import Any

import pytest

from evalp.domain import EvalItem
from evalp.judges import (
    PAIRWISE_SCHEMA,
    POINTWISE_SCHEMA,
    ClaudeJudge,
    FakeJudge,
    PairVerdict,
    pairwise_with_swap,
)
from tests.conftest import FakeAnthropic, fake_message

ITEM = EvalItem(id="i1", input={"question": "How many days of leave?"}, reference="24 days of leave.")


async def test_fake_judge_pointwise_scale() -> None:
    j = FakeJudge()
    assert (await j.pointwise("r", ITEM, "24 days of leave.")).score == 5
    assert (await j.pointwise("r", ITEM, "nothing relevant")).score == 1


async def test_swap_consistent_winner() -> None:
    out = await pairwise_with_swap(FakeJudge(), "r", ITEM, "wrong answer", "24 days of leave.")
    assert out.winner == "B" and out.consistent


async def test_swap_detects_position_bias_and_records_tie() -> None:
    biased = FakeJudge(position_bias="first")
    out = await pairwise_with_swap(biased, "r", ITEM, "wrong answer", "24 days of leave.")
    assert out.winner == "tie" and out.consistent is False
    assert out.first_order.winner == "first" and out.swapped_order.winner == "first"


async def test_swap_failed_call_gives_no_verdict() -> None:
    class Broken(FakeJudge):
        async def pairwise(self, rubric: str, item: EvalItem, first: str, second: str) -> PairVerdict:
            return PairVerdict(winner=None, outcome="error")

    out = await pairwise_with_swap(Broken(), "r", ITEM, "a", "b")
    assert out.winner is None


def _assert_house_request_shape(call: dict[str, Any], schema: dict[str, Any]) -> None:
    assert call["model"] == "claude-opus-5-5"
    assert call["thinking"] == {"type": "adaptive"}
    assert call["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": schema}}
    assert call["betas"] == ["server-side-fallback-2026-07-01"] and call["fallbacks"] == "default"
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    for forbidden in ("temperature", "top_p", "top_k", "tool_choice", "budget_tokens"):
        assert forbidden not in call
    assert call["messages"][-1]["role"] == "user"  # no assistant prefill


async def test_claude_judge_pointwise_structured_output() -> None:
    client = FakeAnthropic([fake_message(json.dumps({"reasoning": "matches", "score": 4}))])
    judge = ClaudeJudge(client=client)
    v = await judge.pointwise("Rubric X", ITEM, "24 days <b>")
    assert v.score == 4 and v.outcome == "ok"
    assert v.input_tokens == 1100 and v.output_tokens == 50
    # 100 in * $4 + 50 out * $20 + 1000 cache-read * $0.20, per million
    assert v.cost_usd == pytest.approx((100 * 4 + 50 * 20 + 1000 * 0.2) / 1e6)
    call = client.calls[0]
    _assert_house_request_shape(call, POINTWISE_SCHEMA)
    assert "Rubric X" in call["system"][0]["text"]
    assert "24 days &lt;b&gt;" in call["messages"][0]["content"]  # untrusted output is escaped


async def test_claude_judge_pairwise_maps_letters() -> None:
    client = FakeAnthropic([fake_message(json.dumps({"reasoning": "B better", "winner": "B"}))])
    v = await ClaudeJudge(client=client).pairwise("r", ITEM, "a", "b")
    assert v.winner == "second"
    _assert_house_request_shape(client.calls[0], PAIRWISE_SCHEMA)


async def test_claude_judge_refusal_is_its_own_outcome() -> None:
    client = FakeAnthropic([fake_message(stop_reason="refusal", category="cyber")])
    v = await ClaudeJudge(client=client).pointwise("r", ITEM, "x")
    assert v.score is None and v.outcome == "refusal" and "cyber" in v.reasoning


async def test_claude_judge_out_of_range_score_is_invalid() -> None:
    client = FakeAnthropic([fake_message(json.dumps({"reasoning": "?", "score": 9}))])
    v = await ClaudeJudge(client=client).pointwise("r", ITEM, "x")
    assert v.score is None and v.outcome == "invalid"


async def test_claude_judge_api_error_is_reported_not_raised() -> None:
    import anthropic
    import httpx

    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.APIConnectionError(request=req)  # type: ignore[arg-type]
    v = await ClaudeJudge(client=FakeAnthropic([err])).pointwise("r", ITEM, "x")
    assert v.outcome == "error" and v.score is None
