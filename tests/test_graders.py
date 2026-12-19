"""Every grader, against hand-computed values."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from evalp.domain import EvalItem
from evalp.graders import (
    MRR,
    NDCG,
    Contains,
    ExactMatch,
    HitAtK,
    JsonSchemaGrader,
    PointwiseJudgeGrader,
    RegexMatch,
    TokenF1,
    build_grader,
)
from evalp.graders.retrieval import dcg, ndcg_at_k, reciprocal_rank
from evalp.judges import FakeJudge
from evalp.text import normalize_answer, token_f1
from tests.conftest import response


def item(**kw: object) -> EvalItem:
    base: dict[str, object] = {"id": "x", "input": {"question": "q?"}}
    base.update(kw)
    return EvalItem.model_validate(base)


# ---------------------------------------------------------------- text


def test_normalize_answer_squad_rules() -> None:
    assert normalize_answer("The  Cat, sat!") == "cat sat"
    assert normalize_answer("An apple a day") == "apple day"


def test_token_f1_known_value() -> None:
    # pred {cat, sat} vs ref {cat, sat, on, mat}: P = 1, R = 0.5 -> F1 = 2/3
    assert token_f1("the cat sat", "cat sat on the mat") == pytest.approx(2 / 3)
    assert token_f1("", "") == 1.0
    assert token_f1("x", "") == 0.0
    assert token_f1("dog", "cat") == 0.0


def test_token_f1_counts_duplicates() -> None:
    # pred [a1 a1 b], ref [a1 b b]: overlap = 1 (a1) + 1 (b) = 2, P = R = 2/3
    assert token_f1("a1 a1 b", "a1 b b") == pytest.approx(2 / 3)


# ---------------------------------------------------------------- deterministic graders


async def test_exact_match_normalized_and_strict() -> None:
    it = item(reference="Paris")
    assert (await ExactMatch().grade(it, response("paris."))).score == 1.0
    assert (await ExactMatch(normalize=False).grade(it, response("paris"))).score == 0.0
    assert (await ExactMatch(normalize=False).grade(it, response(" Paris "))).score == 1.0
    assert (await ExactMatch().grade(item(), response("x"))).score is None


async def test_regex_suite_pattern_and_item_pattern() -> None:
    g = RegexMatch(pattern=r"PAY-\d{4}")
    assert (await g.grade(item(), response("see pay-5021"))).score == 1.0
    assert (await RegexMatch(pattern=r"PAY-\d{4}", ignore_case=False).grade(item(), response("pay-5021"))).score == 0.0
    per_item = RegexMatch()
    assert (await per_item.grade(item(metadata={"pattern": "INV-1001"}), response("id INV-1001"))).score == 1.0
    assert (await per_item.grade(item(), response("x"))).score is None


SCHEMA = {
    "type": "object",
    "required": ["id", "amount"],
    "properties": {"id": {"type": "string"}, "amount": {"type": "number", "exclusiveMinimum": 0}},
    "additionalProperties": False,
}


async def test_json_schema_valid_invalid_and_fenced() -> None:
    g = JsonSchemaGrader(schema=SCHEMA)
    assert (await g.grade(item(), response('{"id": "a", "amount": 3}'))).score == 1.0
    assert (await g.grade(item(), response('```json\n{"id": "a", "amount": 3}\n```'))).score == 1.0
    bad = await g.grade(item(), response('{"id": "a", "amount": -1, "x": 1}'))
    assert bad.score == 0.0 and bad.details["errors"]
    broken = await g.grade(item(), response("not json"))
    assert broken.score == 0.0 and "invalid JSON" in broken.details["error"]


def test_json_schema_rejects_invalid_schema() -> None:
    from jsonschema.exceptions import SchemaError

    with pytest.raises(SchemaError):
        JsonSchemaGrader(schema={"type": "not-a-type"})


async def test_token_f1_grader_threshold() -> None:
    g = TokenF1(pass_threshold=0.7)
    r = await g.grade(item(reference="cat sat on the mat"), response("the cat sat"))
    assert r.score == pytest.approx(2 / 3) and r.passed is False
    assert (await g.grade(item(), response("x"))).score is None


async def test_contains_all_and_any() -> None:
    it = item(must_contain=["24", "days"])
    r = await Contains().grade(it, response("You get 24 weeks"))
    assert r.score == 0.5 and r.passed is False and r.details["missing"] == ["days"]
    assert (await Contains().grade(it, response("24 DAYS"))).score == 1.0
    assert (await Contains(mode="any").grade(it, response("24 weeks"))).score == 1.0
    assert (await Contains().grade(item(), response("x"))).score is None


# ---------------------------------------------------------------- retrieval


def test_dcg_and_ndcg_textbook_example() -> None:
    # Graded relevance in rank order 3,2,3,0,1,2 -> DCG = 6.861; ideal 3,3,3,2,2,2 -> 8.740; nDCG = 0.785
    rel = {"d1": 3, "d2": 2, "d3": 3, "d4": 0, "d5": 1, "d6": 2, "d7": 3, "d8": 2}
    retrieved = ["d1", "d2", "d3", "d4", "d5", "d6"]
    assert dcg([3, 2, 3, 0, 1, 2]) == pytest.approx(6.861, abs=1e-3)
    assert dcg([3, 3, 3, 2, 2, 2]) == pytest.approx(8.740, abs=1e-3)
    assert ndcg_at_k(retrieved, {k: float(v) for k, v in rel.items()}, 6) == pytest.approx(0.785, abs=1e-3)


def test_ndcg_binary_single_relevant_at_rank_two() -> None:
    assert ndcg_at_k(["a", "b"], {"b": 1.0}, 5) == pytest.approx(1 / math.log2(3))


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b", "c"], {"c"}, k=2) == 0.0
    assert reciprocal_rank([], {"c"}) == 0.0


async def test_retrieval_graders() -> None:
    it = item(relevant_ids=["c.md"])
    r = response(retrieved_ids=["a.md", "b.md", "c.md"])
    assert (await HitAtK(k=1).grade(it, r)).score == 0.0
    assert (await HitAtK(k=3).grade(it, r)).score == 1.0
    assert (await MRR().grade(it, r)).score == pytest.approx(1 / 3)
    assert (await NDCG(k=5).grade(it, r)).score == pytest.approx(0.5)  # 1/log2(4)
    assert HitAtK(k=3).name == "hit@3" and NDCG(k=10).name == "ndcg@10" and MRR(k=5).name == "mrr@5"
    assert (await MRR().grade(item(), r)).score is None


async def test_graded_relevance_overrides_binary() -> None:
    it = item(relevant_ids=["a"], relevance={"a": 1.0, "b": 3.0})
    r = response(retrieved_ids=["a", "b"])
    expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
    assert (await NDCG(k=2).grade(it, r)).score == pytest.approx(expected)


# ---------------------------------------------------------------- judge grader + factory


async def test_pointwise_judge_grader_normalizes_score() -> None:
    g = PointwiseJudgeGrader(judge=FakeJudge(), rubric="be correct")
    it = item(reference="the answer is 42")
    perfect = await g.grade(it, response("the answer is 42"))
    assert perfect.score == 1.0 and perfect.passed and perfect.details["raw_score"] == 5
    wrong = await g.grade(it, response("no idea"))
    assert wrong.score == 0.0 and wrong.passed is False


def test_build_grader_factory(tmp_path: Path) -> None:
    (tmp_path / "r.md").write_text("rubric text", encoding="utf-8")
    judge = FakeJudge()
    assert build_grader({"type": "hit_at_k", "k": 5}, judge, tmp_path).name == "hit@5"
    jg = build_grader({"type": "judge", "rubric_file": "r.md"}, judge, tmp_path)
    assert isinstance(jg, PointwiseJudgeGrader) and jg.rubric == "rubric text"
    with pytest.raises(ValueError):
        build_grader({"type": "nope"}, judge, tmp_path)
    with pytest.raises(ValueError):
        build_grader({"type": "judge"}, judge, tmp_path)
