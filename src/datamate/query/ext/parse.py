"""Extension question parser: 2 votes + repair; disagreement -> abstain."""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter, ValidationError

from datamate.config import settings
from datamate.llm.client import LLMError, LLMUnavailable
from datamate.query.adjudicate import differ_only_in_ranges, pick_period_reading
from datamate.query.context import ShopContext
from datamate.query.convert import ConvertError
from datamate.query.ext.convert import to_ext_query_spec
from datamate.query.ext.prompts import (
    EXT_EXAMPLE_MASK_WORDS,
    build_ext_messages,
    build_ext_messages_from_examples,
    ext_few_shots,
    select_ext_few_shots,
)
from datamate.query.ext.schema import EXT_TOP_LEVEL_KEYS, ext_parsed_schema
from datamate.query.ext.select import rank_examples
from datamate.query.ext.spec import ExtQuerySpec, NoneQuery
from datamate.query.parse import ParseAttempt, fit_examples
from datamate.query.product_match import product_matcher
from datamate.rules.model import RuleConfig
from datamate.timeres.calendar import CalendarError, LunarCalendar
from datamate.timeres.periods import PeriodError, PeriodExpr, resolve

_MAX_TOKENS = 400
_PERIOD_ADAPTER: TypeAdapter[PeriodExpr] = TypeAdapter(PeriodExpr)


@dataclass
class ExtParseResult:
    spec: ExtQuerySpec | None
    reason: str | None
    attempts: list[ParseAttempt]
    # True when one vote said "none" and the others agreed on this spec; the pipeline
    # then asks the verifier for a stricter p_yes (settings.ext_verify_threshold_split).
    split_vote: bool = False
    # True when the votes differed only in date ranges and the tie-break picked one.
    period_adjudicated: bool = False
    third_vote: dict[str, Any] | None = None


def parse_ext_question(
    question: str,
    ctx: ShopContext,
    client: Any,
    rules: RuleConfig,
    cal: LunarCalendar,
    as_of: datetime.date,
    votes: int | None = None,
) -> ExtParseResult:
    """Parse a product-family question. Called only when the main parser is out of scope."""
    vote_count = settings.parse_votes if votes is None else votes
    products = ctx.product_candidates(question)
    schema = ext_parsed_schema(ctx, products)
    same_product = product_matcher(question, ctx.product_names, client)
    attempts: list[ParseAttempt] = []
    outcomes: list[tuple[str, ExtQuerySpec | None]] = []
    for few_shot_set in range(vote_count):
        messages, dropped, kept = _fit_messages(question, as_of, ctx, few_shot_set, client)
        outcomes.append(
            _vote(
                question,
                few_shot_set,
                messages,
                schema,
                client,
                as_of,
                attempts,
                dropped,
                same_product,
                few_shots_kept=kept,
            )
        )
    result = _decide(outcomes, attempts, as_of, rules, cal, question, client)
    if result.reason == "disagreement" and settings.ext_third_vote_log:
        specs = [spec for _status, spec in outcomes if spec is not None]
        first_keys = [ext_semantic_key(spec, as_of, rules, cal) for spec in specs]
        result.third_vote = _run_third_vote(
            question,
            as_of,
            ctx,
            schema,
            client,
            rules,
            cal,
            same_product,
            first_keys,
        )
    return result


def _fit_messages(
    question: str,
    as_of: datetime.date,
    ctx: ShopContext,
    few_shot_set: int,
    client: Any,
) -> tuple[list[dict[str, str]], int, list[int] | None]:
    total = len(ext_few_shots(few_shot_set))
    messages, dropped = fit_examples(
        total,
        lambda keep: build_ext_messages(question, as_of, ctx, few_shot_set, example_limit=keep),
        client,
        budget=settings.ext_prompt_budget_tokens,
    )
    kept: list[int] | None = None
    if settings.ext_few_shot_select:
        indices, _selected = select_ext_few_shots(question, few_shot_set, total - dropped)
        kept = list(indices)
    return messages, dropped, kept


def _run_third_vote(
    question: str,
    as_of: datetime.date,
    ctx: ShopContext,
    schema: dict[str, Any],
    client: Any,
    rules: RuleConfig,
    cal: LunarCalendar,
    same_product: Callable[[str], bool] | None,
    first_keys: list[str],
) -> dict[str, Any]:
    joined = ext_few_shots(0) + ext_few_shots(1)
    ranked_indices = rank_examples(
        question,
        [ex.question for ex in joined],
        mask=EXT_EXAMPLE_MASK_WORDS,
    )
    ranked_examples = [joined[i] for i in ranked_indices]
    total = len(ranked_examples)
    try:
        messages, dropped = fit_examples(
            total,
            lambda keep: build_ext_messages_from_examples(
                question,
                as_of,
                ctx,
                list(reversed(ranked_examples[: max(keep, 0)])),
            ),
            client,
            budget=settings.ext_prompt_budget_tokens,
        )
        third_attempts: list[ParseAttempt] = []
        status, spec = _vote(
            question,
            2,
            messages,
            schema,
            client,
            as_of,
            third_attempts,
            dropped,
            same_product,
        )
        raw_json = third_attempts[-1].raw_json if third_attempts else None
        agrees_with: list[int] = []
        if status == "ok" and spec is not None:
            third_key = ext_semantic_key(spec, as_of, rules, cal)
            agrees_with = [i for i, k in enumerate(first_keys) if k == third_key]
        return {
            "status": status,
            "raw_json": raw_json,
            "few_shots_dropped": dropped,
            "agrees_with": agrees_with,
        }
    except LLMUnavailable:
        raise
    except Exception:  # noqa: BLE001 — never turn disagreement into another reason
        return {
            "status": "fail",
            "raw_json": None,
            "few_shots_dropped": 0,
            "agrees_with": [],
        }


def _vote(
    question: str,
    few_shot_set: int,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    client: Any,
    as_of: datetime.date,
    attempts: list[ParseAttempt],
    few_shots_dropped: int,
    same_product: Callable[[str], bool] | None = None,
    few_shots_kept: list[int] | None = None,
) -> tuple[str, ExtQuerySpec | None]:
    raw, error = _call(client, messages, schema)
    attempts.append(ParseAttempt(few_shot_set, raw, error, few_shots_dropped, few_shots_kept))
    if error is not None or raw is None:
        return "fail", None
    try:
        spec = to_ext_query_spec(raw, as_of, question, same_product)
    except ConvertError as exc:
        attempts[-1] = ParseAttempt(few_shot_set, raw, str(exc), few_shots_dropped, few_shots_kept)
        retried = _retry(messages, raw, str(exc))
        second, second_error = _call(client, retried, schema)
        if second_error is not None or second is None:
            attempts.append(
                ParseAttempt(
                    few_shot_set,
                    second,
                    second_error or "empty response",
                    few_shots_dropped,
                    few_shots_kept,
                )
            )
            return "fail", None
        try:
            spec = to_ext_query_spec(second, as_of, question, same_product)
        except ConvertError as retry_exc:
            attempts.append(
                ParseAttempt(
                    few_shot_set, second, str(retry_exc), few_shots_dropped, few_shots_kept
                )
            )
            return "fail", None
        attempts.append(
            ParseAttempt(few_shot_set, second, None, few_shots_dropped, few_shots_kept)
        )
        return _outcome(spec)
    return _outcome(spec)


def _outcome(spec: ExtQuerySpec) -> tuple[str, ExtQuerySpec | None]:
    if isinstance(spec, NoneQuery) or spec.family == "none":
        return "out", None
    return "ok", spec


def _retry(messages: list[dict[str, str]], raw: dict[str, Any], error: str) -> list[dict[str, str]]:
    return [
        *messages,
        {"role": "assistant", "content": json.dumps(raw, ensure_ascii=False)},
        {
            "role": "user",
            "content": f"That JSON is invalid: {error}. Return a corrected object.",
        },
    ]


def _call(
    client: Any, messages: list[dict[str, str]], schema: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        raw = client.chat_json(
            messages,
            schema,
            "ExtParsedQuestion",
            max_tokens=_MAX_TOKENS,
            required_keys=list(EXT_TOP_LEVEL_KEYS),
        )
    except LLMUnavailable:
        raise
    except LLMError as exc:
        return None, str(exc)
    if not isinstance(raw, dict):
        return None, "response is not an object"
    return raw, None


def _decide(
    outcomes: list[tuple[str, ExtQuerySpec | None]],
    attempts: list[ParseAttempt],
    as_of: datetime.date,
    rules: RuleConfig,
    cal: LunarCalendar,
    question: str | None = None,
    client: Any = None,
) -> ExtParseResult:
    if all(status == "out" for status, _spec in outcomes):
        return ExtParseResult(spec=None, reason="out_of_scope", attempts=attempts)
    if any(status == "fail" for status, _spec in outcomes):
        return ExtParseResult(spec=None, reason="parse_error", attempts=attempts)
    specs = [spec for _status, spec in outcomes if spec is not None]
    if not specs:
        return ExtParseResult(spec=None, reason="parse_error", attempts=attempts)
    keys = [ext_semantic_key(spec, as_of, rules, cal) for spec in specs]
    if len(set(keys)) != 1:
        if (
            settings.period_adjudicate
            and question is not None
            and client is not None
            and len(specs) == 2
            and differ_only_in_ranges(keys[0], keys[1])
        ):
            choice = pick_period_reading(question, as_of, keys[0], keys[1], client)
            if choice is not None:
                return ExtParseResult(
                    spec=specs[choice], reason=None, attempts=attempts, period_adjudicated=True
                )
        return ExtParseResult(spec=None, reason="disagreement", attempts=attempts)
    split = any(status == "out" for status, _spec in outcomes)
    return ExtParseResult(spec=specs[0], reason=None, attempts=attempts, split_vote=split)


def ext_semantic_key(
    spec: ExtQuerySpec, as_of: datetime.date, rules: RuleConfig, cal: LunarCalendar
) -> str:
    """Canonical JSON with periods replaced by resolved date ranges."""
    resolved = _resolve_periods(spec.model_dump(mode="json"), as_of, rules, cal)
    return json.dumps(resolved, sort_keys=True, ensure_ascii=False)


def _resolve_periods(node: Any, as_of: datetime.date, rules: Any, cal: LunarCalendar) -> Any:
    if isinstance(node, dict) and node.get("kind") is not None:
        try:
            window = resolve(_PERIOD_ADAPTER.validate_python(node), as_of, rules, cal)
        except (PeriodError, CalendarError, ValidationError, ValueError):
            return {"unresolved": node}
        return {"range": [window.start.isoformat(), window.end.isoformat()]}
    if isinstance(node, dict):
        return {key: _resolve_periods(value, as_of, rules, cal) for key, value in node.items()}
    if isinstance(node, list):
        return [_resolve_periods(item, as_of, rules, cal) for item in node]
    return node
