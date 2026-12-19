from __future__ import annotations

import json

import httpx
import pytest

from evalp.domain import EvalItem
from evalp.prompts import PromptRegistry
from evalp.targets import FakeTarget, HttpTarget, TargetError, build_target, config_hash
from evalp.targets.claude import ClaudeTarget
from evalp.targets.http import PathError, extract, render_payload
from tests.conftest import ROOT, FakeAnthropic, fake_message, make_items

ITEM = EvalItem(id="q1", input={"question": "What is PAY-5021?", "k": 3}, reference="Gateway timeout.", relevant_ids=["r.md"])


# ---------------------------------------------------------------- fake


async def test_fake_target_is_deterministic_and_degrades_reproducibly() -> None:
    items = make_items(100)
    a, b = FakeTarget(degrade=0.3, seed=1), FakeTarget(degrade=0.3, seed=1)
    ra = [await a.invoke(i) for i in items]
    rb = [await b.invoke(i) for i in items]
    assert [r.text for r in ra] == [r.text for r in rb]
    degraded = sum(1 for i in items if a.is_degraded(i.id))
    assert 15 <= degraded <= 45  # ~30% of 100
    # Monotone: every item degraded at 0.1 is also degraded at 0.3 (same seed).
    low = FakeTarget(degrade=0.1, seed=1)
    assert all(a.is_degraded(i.id) for i in items if low.is_degraded(i.id))


async def test_fake_target_retrieval_ranking_and_failures() -> None:
    ok = await FakeTarget().invoke(ITEM)
    assert ok.text == "Gateway timeout." and ok.retrieved_ids[0] == "r.md"
    bad = await FakeTarget(degrade=1.0).invoke(ITEM)
    assert bad.retrieved_ids[-1] == "r.md" and bad.text != ITEM.reference
    flaky = FakeTarget(fail_first=1)
    with pytest.raises(TargetError) as ei:
        await flaky.invoke(ITEM)
    assert ei.value.retryable
    assert (await flaky.invoke(ITEM)).outcome == "ok"
    refusing = FakeTarget(refuse_tag="unsafe")
    assert (await refusing.invoke(ITEM.model_copy(update={"tags": ["unsafe"]}))).outcome == "refusal"


def test_config_hash_changes_with_config_only() -> None:
    assert config_hash(FakeTarget(seed=1)) == config_hash(FakeTarget(seed=1))
    assert config_hash(FakeTarget(seed=1)) != config_hash(FakeTarget(seed=2))
    assert config_hash(FakeTarget(fail_first=3)) == config_hash(FakeTarget())  # not output-relevant


# ---------------------------------------------------------------- http


def test_extract_paths() -> None:
    data = {"answer": "x", "citations": [{"filename": "a"}, {"filename": "b"}], "n": {"m": [5, 6]}}
    assert extract(data, "answer") == "x"
    assert extract(data, "citations[*].filename") == ["a", "b"]
    assert extract(data, "citations[1].filename") == "b"
    assert extract(data, "n.m[0]") == 5
    with pytest.raises(PathError):
        extract(data, "missing")
    with pytest.raises(PathError):
        extract(data, "citations[9].filename")


def test_render_payload_keeps_types() -> None:
    ctx = {"id": "q1", "input": {"question": "hi", "k": 3}, "metadata": {}}
    out = render_payload({"q": "{{input.question}}", "k": "{{input.k}}", "s": "id={{id}}", "l": ["{{id}}"]}, ctx)
    assert out == {"q": "hi", "k": 3, "s": "id=q1", "l": ["q1"]}


async def test_http_target_calls_endpoint_like_the_rag_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_KEY", "secret-123")
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["key"] = request.headers.get("x-api-key")
        return httpx.Response(
            200,
            json={
                "answer": "PAY-5021 means the gateway timed out [1].",
                "citations": [{"filename": "r.md"}, {"filename": "r.md"}, {"filename": "h.md"}],
                "model": "fake-extractive",
            },
        )

    t = HttpTarget(
        url="http://rag.local/v1/query",
        payload={"question": "{{input.question}}", "top_k": 5},
        headers={"X-API-Key": "${RAG_API_KEY}"},
        text_path="answer",
        retrieved_ids_path="citations[*].filename",
        transport=httpx.MockTransport(handler),
    )
    r = await t.invoke(ITEM)
    await t.aclose()
    assert seen == {"body": {"question": "What is PAY-5021?", "top_k": 5}, "key": "secret-123"}
    assert r.text.startswith("PAY-5021") and r.retrieved_ids == ["r.md", "h.md"] and r.model == "fake-extractive"
    assert "secret-123" not in json.dumps(t.config())  # secrets never reach the cache key / run record


@pytest.mark.parametrize(("status", "retryable"), [(503, True), (429, True), (400, False), (401, False)])
async def test_http_target_status_mapping(status: int, retryable: bool) -> None:
    t = HttpTarget(
        url="http://x/q", payload={}, text_path="answer",
        transport=httpx.MockTransport(lambda r: httpx.Response(status, text="nope")),
    )
    with pytest.raises(TargetError) as ei:
        await t.invoke(ITEM)
    assert ei.value.retryable is retryable


async def test_http_target_bad_response_shape_is_not_retryable() -> None:
    t = HttpTarget(
        url="http://x/q", payload={}, text_path="answer",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"other": 1})),
    )
    with pytest.raises(TargetError) as ei:
        await t.invoke(ITEM)
    assert not ei.value.retryable


async def test_http_target_missing_env_var() -> None:
    t = HttpTarget(
        url="http://x/q", payload={}, text_path="a", headers={"K": "${EVALP_DEFINITELY_UNSET}"},
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"a": 1})),
    )
    with pytest.raises(TargetError, match="EVALP_DEFINITELY_UNSET"):
        await t.invoke(ITEM)


# ---------------------------------------------------------------- claude


def _prompt():  # type: ignore[no-untyped-def]
    return PromptRegistry(ROOT / "evals" / "prompts").get("rag_answer@v1")


async def test_claude_target_request_shape_and_accounting() -> None:
    client = FakeAnthropic([fake_message("24 days.")])
    t = ClaudeTarget(prompt=_prompt(), client=client)
    r = await t.invoke(ITEM)
    assert r.outcome == "ok" and r.text == "24 days."
    assert (r.input_tokens, r.output_tokens, r.cache_read_tokens) == (100, 50, 1000)
    assert r.cost_usd == pytest.approx((100 * 4 + 50 * 20 + 1000 * 0.2) / 1e6)
    call = client.calls[0]
    assert call["thinking"] == {"type": "adaptive"} and call["output_config"] == {"effort": "medium"}
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "<question>What is PAY-5021?</question>" in call["messages"][0]["content"]
    for forbidden in ("temperature", "top_p", "top_k", "tool_choice"):
        assert forbidden not in call


async def test_claude_target_refusal_outcome() -> None:
    t = ClaudeTarget(prompt=_prompt(), client=FakeAnthropic([fake_message(stop_reason="refusal", category="bio")]))
    r = await t.invoke(ITEM)
    assert r.outcome == "refusal" and r.raw["refusal_category"] == "bio" and r.text == ""


def test_claude_target_config_hash_tracks_prompt_content() -> None:
    reg = PromptRegistry(ROOT / "evals" / "prompts")
    v1 = ClaudeTarget(prompt=reg.get("rag_answer@v1"), client=object())
    v2 = ClaudeTarget(prompt=reg.get("rag_answer@v2"), client=object())
    assert config_hash(v1) != config_hash(v2)


def test_build_target_factory(settings) -> None:  # type: ignore[no-untyped-def]
    reg = PromptRegistry(settings.prompts_dir)
    assert isinstance(build_target({"type": "fake", "seed": 3}, reg, settings), FakeTarget)
    with pytest.raises(ValueError):
        build_target({"type": "bogus"}, reg, settings)
    with pytest.raises(ValueError):
        build_target({"type": "claude"}, reg, settings)
