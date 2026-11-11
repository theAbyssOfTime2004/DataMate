"""Tests for E7: similarity-based few-shot selection, extra coverage, and third-vote log."""

from __future__ import annotations

import datetime
import json
from typing import Any

import pytest

from datamate.config import settings
from datamate.llm.client import LLMError, LLMUnavailable
from datamate.query.ext.convert import to_ext_query_spec
from datamate.query.ext.parse import parse_ext_question
from datamate.query.ext.prompts import (
    EXAMPLE_CONTEXT,
    EXT_EXAMPLE_MASK_WORDS,
    EXT_FEW_SHOT_EXTRA,
    EXT_FEW_SHOT_SETS,
    build_ext_messages,
    ext_few_shots,
    select_ext_few_shots,
)
from datamate.query.ext.schema import ext_parsed_schema
from datamate.query.ext.select import rank_examples
from datamate.query.parse import ParseAttempt
from datamate.rules import RuleConfig
from datamate.systems.pipeline import _attempt_dict
from datamate.timeres import LunarCalendar

AS_OF = datetime.date(2024, 8, 15)


def test_rank_examples_determinism_ties_diacritics_and_mask() -> None:
    examples = [
        "Tong doanh thu thang 7",
        "Tong doanh thu thang 7",
        "Khach con no bao nhieu tien",
    ]
    first = rank_examples("Khách còn nợ bao nhiêu tiền?", examples)
    second = rank_examples("Khách còn nợ bao nhiêu tiền?", examples)
    unaccented = rank_examples("Khach con no bao nhieu tien", examples)
    assert first == second == unaccented
    assert first[0] == 2
    # Identical score ties break by lower index (0 before 1).
    assert first.index(0) < first.index(1)

    # Masked words do not count: two texts sharing only masked words score 0 -> tie order 0, 1.
    masked_only = rank_examples(
        "Cửa hàng An Bình có Sữa tươi hộp",
        [
            "Nước cam ép",
            "An Bình bán Sữa tươi hộp",
        ],
        mask=EXT_EXAMPLE_MASK_WORDS,
    )
    assert masked_only == [0, 1]


def test_rank_examples_debt_beats_product_qty_in_set1(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ext_few_shot_select", False)
    set1 = ext_few_shots(1)
    ranked = rank_examples(
        "Tính đến hết hôm nay khách còn nợ tổng bao nhiêu tiền?",
        [ex.question for ex in set1],
        mask=EXT_EXAMPLE_MASK_WORDS,
    )
    debt_indices = {
        i
        for i, ex in enumerate(set1)
        if ex.parsed["family"] in {"debt_total", "top_debtors", "debt_aging", "debt_added", "debt_collected", "customer_debt_flow"}
    }
    qty_indices = {i for i, ex in enumerate(set1) if ex.parsed["family"] == "qty_sold"}
    assert debt_indices and qty_indices
    best_debt_pos = min(ranked.index(i) for i in debt_indices)
    best_qty_pos = min(ranked.index(i) for i in qty_indices)
    assert best_debt_pos < best_qty_pos


@pytest.mark.parametrize("few_shot_set", [0, 1])
def test_setting_off_keeps_leading_k_examples(
    monkeypatch: pytest.MonkeyPatch, few_shot_set: int
) -> None:
    monkeypatch.setattr(settings, "ext_few_shot_select", False)
    question = "Khach con no tong bao nhieu tien cuoi hom nay"
    full = build_ext_messages(question, AS_OF, EXAMPLE_CONTEXT, few_shot_set)
    examples = ext_few_shots(few_shot_set)
    assert len(full) == 1 + 2 * len(examples) + 1

    for k in (0, 1, 5, len(examples)):
        sliced = build_ext_messages(
            question, AS_OF, EXAMPLE_CONTEXT, few_shot_set, example_limit=k
        )
        # System + 2*k example turns + final user turn
        expected = [full[0], *full[1 : 1 + 2 * k], full[-1]]
        assert sliced == expected


@pytest.mark.parametrize("few_shot_set", [0, 1])
def test_setting_on_nested_original_order_and_top_included(
    monkeypatch: pytest.MonkeyPatch, few_shot_set: int
) -> None:
    monkeypatch.setattr(settings, "ext_few_shot_select", True)
    question = "Gia tri hang ton kho cuoi ngay hom qua la bao nhieu"
    examples = ext_few_shots(few_shot_set)
    ranked = rank_examples(
        question, [ex.question for ex in examples], mask=EXT_EXAMPLE_MASK_WORDS
    )
    top_idx = ranked[0]

    prev_kept: set[int] = set()
    for k in range(1, len(examples) + 1):
        indices, chosen = select_ext_few_shots(question, few_shot_set, k)
        assert len(indices) == k
        assert list(indices) == sorted(indices)
        assert top_idx in indices
        assert prev_kept.issubset(indices)
        prev_kept = set(indices)

        msgs = build_ext_messages(
            question, AS_OF, EXAMPLE_CONTEXT, few_shot_set, example_limit=k
        )
        assistant_jsons = [json.loads(m["content"]) for m in msgs if m["role"] == "assistant"]
        assert assistant_jsons == [ex.parsed for ex in chosen]


@pytest.mark.parametrize("event_families", [False, True])
@pytest.mark.parametrize("few_shot_set", [0, 1])
def test_every_schema_family_covered_in_both_sets(
    monkeypatch: pytest.MonkeyPatch, event_families: bool, few_shot_set: int
) -> None:
    monkeypatch.setattr(settings, "ext_few_shot_select", True)
    monkeypatch.setattr(settings, "event_families", event_families)
    expected = set(ext_parsed_schema(EXAMPLE_CONTEXT, [])["properties"]["family"]["enum"])
    present = {ex.parsed["family"] for ex in ext_few_shots(few_shot_set)}
    assert expected <= present


def test_every_base_and_extra_example_converts_to_its_own_family() -> None:
    for group in (*EXT_FEW_SHOT_SETS, *EXT_FEW_SHOT_EXTRA):
        for ex in group:
            spec = to_ext_query_spec(ex.parsed, ex.as_of, ex.question)
            assert spec.family == ex.parsed["family"]


class _ScriptedExtClient:
    def __init__(self, responses: list[Any], budget_chars: int = 100_000) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []
        self.budget_chars = budget_chars

    def count_tokens(self, text: str) -> int:
        # Scale so default 6000 budget matches budget_chars characters.
        return int(len(text) * 6000 / self.budget_chars)

    def chat_json(
        self, messages: list[dict[str, str]], schema: dict[str, Any], name: str, **_: Any
    ) -> Any:
        del schema, name
        self.calls.append(messages)
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _raw_ext(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "family": "none",
        "product": None,
        "base_unit": None,
        "category": None,
        "size": None,
        "period": None,
        "k": None,
        "by": None,
        "mode": None,
        "output": None,
        "n": None,
        "n_days": None,
        "date": None,
        "x": None,
        "op": None,
        "buckets": None,
        "unit": None,
        "active_ingredient": None,
        "employee": None,
        "customer": None,
    }
    base.update(overrides)
    return base


def _raw_period(kind: str, **fields: Any) -> dict[str, Any]:
    from datamate.query.parse_schema import PERIOD_FIELDS

    row: dict[str, Any] = {name: None for name in PERIOD_FIELDS}
    row["kind"] = kind
    row.update(fields)
    return row


def test_third_vote_on_disagreement_and_trace_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    vote0 = _raw_ext(family="gross_profit", period=_raw_period("month", month=7, year=2024))
    vote1 = _raw_ext(family="net_profit", period=_raw_period("month", month=7, year=2024))
    vote2_matches_1 = _raw_ext(family="net_profit", period=_raw_period("month", month=7, year=2024))

    # Setting off: 2 calls, third_vote is None, few_shots_kept is None.
    monkeypatch.setattr(settings, "ext_few_shot_select", False)
    monkeypatch.setattr(settings, "ext_third_vote_log", False)
    client_off = _ScriptedExtClient([vote0, vote1])
    res_off = parse_ext_question(
        "Lai thang 7/2024 la bao nhieu",
        EXAMPLE_CONTEXT,
        client_off,
        RuleConfig(),
        LunarCalendar({}),
        AS_OF,
    )
    assert len(client_off.calls) == 2
    assert res_off.spec is None and res_off.reason == "disagreement"
    assert res_off.third_vote is None
    assert all(a.few_shots_kept is None for a in res_off.attempts)
    assert "few_shots_kept" not in _attempt_dict(res_off.attempts[0])

    # Setting on: 3 calls, result stays disagreement, third_vote recorded, few_shots_kept recorded.
    monkeypatch.setattr(settings, "ext_few_shot_select", True)
    monkeypatch.setattr(settings, "ext_third_vote_log", True)
    client_on = _ScriptedExtClient([vote0, vote1, vote2_matches_1], budget_chars=15_000)
    res_on = parse_ext_question(
        "Lai rong thang 7/2024 sau chi phi la bao nhieu",
        EXAMPLE_CONTEXT,
        client_on,
        RuleConfig(),
        LunarCalendar({}),
        AS_OF,
    )
    assert len(client_on.calls) == 3
    assert len(res_on.attempts) == 2
    assert res_on.spec is None
    assert res_on.reason == "disagreement"
    assert res_on.split_vote is False
    assert res_on.third_vote is not None
    assert res_on.third_vote["status"] == "ok"
    assert res_on.third_vote["agrees_with"] == [1]
    assert res_on.third_vote["raw_json"] == vote2_matches_1
    assert isinstance(res_on.third_vote["few_shots_dropped"], int)

    # Prompt of 3rd vote differs from both vote 0 and vote 1, and places most similar example last.
    assert client_on.calls[2] != client_on.calls[0]
    assert client_on.calls[2] != client_on.calls[1]
    joined = ext_few_shots(0) + ext_few_shots(1)
    top_joined_idx = rank_examples(
        "Lai rong thang 7/2024 sau chi phi la bao nhieu",
        [ex.question for ex in joined],
        mask=EXT_EXAMPLE_MASK_WORDS,
    )[0]
    third_assistants = [
        json.loads(m["content"]) for m in client_on.calls[2] if m["role"] == "assistant"
    ]
    assert third_assistants[-1] == joined[top_joined_idx].parsed

    # ParseAttempt carries few_shots_kept and _attempt_dict writes it.
    for att in res_on.attempts:
        assert att.few_shots_kept is not None
        dumped = _attempt_dict(att)
        assert dumped["few_shots_kept"] == att.few_shots_kept


def test_third_vote_out_fail_and_llm_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ext_third_vote_log", True)
    vote0 = _raw_ext(family="gross_profit", period=_raw_period("month", month=7, year=2024))
    vote1 = _raw_ext(family="net_profit", period=_raw_period("month", month=7, year=2024))

    # Third vote says "none" -> status "out", agrees_with [].
    client_out = _ScriptedExtClient([vote0, vote1, _raw_ext(family="none")])
    res_out = parse_ext_question(
        "Lai thang 7/2024", EXAMPLE_CONTEXT, client_out, RuleConfig(), LunarCalendar({}), AS_OF
    )
    assert res_out.reason == "disagreement"
    assert res_out.third_vote is not None
    assert res_out.third_vote["status"] == "out"
    assert res_out.third_vote["agrees_with"] == []

    # Third vote fails with LLMError -> status "fail", disagreement preserved.
    client_fail = _ScriptedExtClient([vote0, vote1, LLMError("bad json")])
    res_fail = parse_ext_question(
        "Lai thang 7/2024", EXAMPLE_CONTEXT, client_fail, RuleConfig(), LunarCalendar({}), AS_OF
    )
    assert res_fail.reason == "disagreement"
    assert res_fail.third_vote is not None
    assert res_fail.third_vote["status"] == "fail"
    assert res_fail.third_vote["agrees_with"] == []

    # LLMUnavailable still propagates.
    client_down = _ScriptedExtClient([vote0, vote1, LLMUnavailable("server down")])
    with pytest.raises(LLMUnavailable):
        parse_ext_question(
            "Lai thang 7/2024", EXAMPLE_CONTEXT, client_down, RuleConfig(), LunarCalendar({}), AS_OF
        )


def test_attempt_dict_omits_few_shots_kept_when_none() -> None:
    plain = ParseAttempt(0, {"in_scope": False}, None, 0)
    assert "few_shots_kept" not in _attempt_dict(plain)
    with_kept = ParseAttempt(0, {"family": "none"}, None, 2, [0, 3, 5])
    assert _attempt_dict(with_kept)["few_shots_kept"] == [0, 3, 5]


def test_ext_budget_overrides_the_shared_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from datamate.query.parse import fit_examples

    class _Counter:
        def count_tokens(self, text: str) -> int:
            return len(text)

    def build(keep: int) -> list[dict[str, str]]:
        return [{"role": "user", "content": "x" * 100}] * keep

    monkeypatch.setattr(settings, "llm_prompt_budget_tokens", 250)
    _messages, dropped = fit_examples(10, build, _Counter())
    assert dropped == 8  # 2 messages of ~105 characters fit in 250
    _messages, dropped = fit_examples(10, build, _Counter(), budget=600)
    assert dropped == 5
