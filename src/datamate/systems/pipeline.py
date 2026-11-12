"""End-to-end QA system: mapping → canonical DuckDB → parse → metrics."""

from __future__ import annotations

import copy
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb

from datamate.config import settings
from datamate.etl import load_or_build_canonical
from datamate.io.profile import BusinessProfile, profile_business
from datamate.io.questions import Question
from datamate.io.raw import BusinessRaw, business_files_key, load_business_cached
from datamate.llm import LLMUnavailable, get_client
from datamate.llm.thinking import ThinkingClient
from datamate.mapping import Mapping, infer_mapping, mapping_fingerprint
from datamate.mapping.cache import load_mapping, mapping_cache_path, store_mapping
from datamate.metrics import MetricEngine
from datamate.metrics.attributes import answer_attr, shop_attributes
from datamate.metrics.engine import RuleUnsupported
from datamate.metrics.events import has_event_log
from datamate.metrics.ext_families import product_base_unit
from datamate.metrics.rank import answer_rank
from datamate.metrics.units import answer_unit
from datamate.parse.plain import plain_question
from datamate.parse.text import expand_short_years, spell_day_words, spell_month_abbrev, untelex
from datamate.query.attributes import describe_attr, parse_attr_question, readme_column_docs
from datamate.query.context import ShopContext, load_shop_context
from datamate.query.defined_terms import (
    match_defined_term,
    match_unit_term,
    ranking_rows,
    related_rows,
    unit_rows,
)
from datamate.query.events import parse_event_question
from datamate.query.ext import parse_ext_question
from datamate.query.ext.verify import verify_description, verify_ext_spec
from datamate.query.missing_attributes import (
    asked_customer_attribute,
    attribute_column_p,
    column_values,
    value_recorded,
)
from datamate.query.missing_groups import asked_product_group, group_is_unrecorded, kind_values
from datamate.query.parse import ParseAttempt, parse_question
from datamate.query.rank import describe_rank, parse_rank_question
from datamate.query.spec import (
    ArgMaxQuery,
    CompareQuery,
    MetricQuery,
    MultiQuery,
    QuerySpec,
    SeriesQuery,
    TrendQuery,
    ValueQuery,
)
from datamate.query.subjective import subjective_probability
from datamate.query.units import describe_unit, parse_unit_question
from datamate.rules import RuleConfig
from datamate.rules.from_rulebook import RulebookConfig, load_split_rulebook
from datamate.rules.parse_rulebook import RuleRow
from datamate.scoring.answer import Answer
from datamate.timeres import LunarCalendar, load_calendar

LLM_UNAVAILABLE = "llm_unavailable"
# Fast-pass abstains that a thinking parse may resolve (reading the question), as opposed
# to data / engine abstains it cannot change.
_THINKING_RETRY_REASONS = frozenset(
    {"disagreement", "parse_error", "out_of_scope", "ext_verify_low"}
)

MappingProvider = Callable[
    [str, str, BusinessRaw, BusinessProfile, Any],
    Mapping | None,
]


def llm_mapping_provider(
    split: str,
    business_id: str,
    raw: BusinessRaw,
    profile: BusinessProfile,
    client: Any,
) -> Mapping | None:
    """Infer a mapping; return None when inference fails or validator errors remain."""
    cache_path = None
    if raw.business_dir.is_dir():
        cache_path = mapping_cache_path(
            split, business_id, business_files_key(raw.business_dir), client
        )
    if cache_path is not None:
        cached = load_mapping(cache_path)
        if cached is not None:
            return cached
    result = infer_mapping(raw, profile, client)
    mapping = result.mapping
    if result.errors or any(issue.severity == "error" for issue in result.issues):
        mapping = None
    # Failures are not stored: an unreachable LLM must not stick to the shop.
    if cache_path is not None and mapping is not None:
        store_mapping(cache_path, mapping)
    return mapping


@dataclass
class _BusinessBundle:
    mapping: Mapping | None
    mapping_fingerprint: str | None
    engine: MetricEngine | None
    context: ShopContext | None
    connection: duckdb.DuckDBPyConnection | None
    rules: RuleConfig
    calendar: LunarCalendar
    warnings: list[str] = field(default_factory=list)
    mapping_failed: bool = False
    rule_notes: list[Any] = field(default_factory=list)
    unsupported_knobs: frozenset[str] = field(default_factory=frozenset)
    rulebook_sha256: str = ""
    # README descriptions of the sales book's columns ("Xe": "dòng xe và biển số").
    attribute_docs: dict[str, str] = field(default_factory=dict)
    # Folded values of raw columns that hold a few kinds (groups the mapping may have missed).
    kind_values: set[str] = field(default_factory=set)
    # Raw tables, and (table, header, folded values) per column built on first use.
    raw_tables: list[Any] = field(default_factory=list)
    raw_columns: list[tuple[str, str, set[str]]] | None = None
    # Item plus add-on cells the ETL could not split (per-product answers abstain).
    unsplit_addon_cells: int = 0
    readme_text: str | None = None
    # Agent shop brief, made on the first agent question of the shop.
    agent_brief: str | None = None
    agent_views: list[Any] | None = None
    brief_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def product_words(self) -> frozenset[str]:
        """Lowercase words of the shop's product names (kept as typed by untelex)."""
        import re as _re

        names = self.context.product_names if self.context is not None else []
        return frozenset(w for n in names for w in _re.findall(r"[a-z]+", n.casefold()))
    # DuckDB connections are not thread-safe; engine calls for one shop take turns.
    lock: threading.Lock = field(default_factory=threading.Lock)


class PipelineSystem:
    """Map shop files, parse the question, then compute with MetricEngine."""

    def __init__(
        self,
        name: str,
        mapping_provider: MappingProvider | None = None,
        client: Any | None = None,
    ) -> None:
        self.name = name
        self.mapping_provider = mapping_provider or llm_mapping_provider
        self._client = client
        self._owns_client = client is None
        self._by_business: dict[tuple[str, str], _BusinessBundle] = {}
        # One lock per shop so a slow mapping blocks only that shop's questions.
        self._build_locks: dict[tuple[str, str], threading.Lock] = {}
        self._build_locks_guard = threading.Lock()
        # RulebookConfig is loaded once per split for the whole run.
        self._rulebook_by_split: dict[str, RulebookConfig] = {}
        self._rulebook_lock = threading.Lock()
        # Rulebook rows that define a ranking term, found once per split.
        self._ranking_rows_by_split: dict[str, list[RuleRow]] = {}
        self._ranking_rows_lock = threading.Lock()
        self._unit_rows_by_split: dict[str, list[RuleRow]] = {}
        self._new_rows_by_split: dict[str, list[RuleRow]] = {}

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = get_client()
        return self._client

    def close(self) -> None:
        for bundle in self._by_business.values():
            if bundle.connection is not None:
                bundle.connection.close()
                bundle.connection = None
        self._by_business.clear()
        if self._owns_client and self._client is not None:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()
            self._client = None

    def answer(self, question: Question, workdir: Path) -> tuple[Answer, dict[str, Any]]:
        answer, trace = self._answer(question, workdir)
        if trace.get("unsplit_addon_cells") and answer.type != "abstain" and _per_product(trace):
            # Some cells hold an item plus add-ons we could not split: per-product and
            # per-group numbers would count those cells as products of their own.
            trace["unsplit_abstain"] = answer.model_dump(mode="json")
            trace["abstain_reason"] = "unsplit_addon_cells"
            return Answer.abstain(), trace
        quarantined = trace.get("quarantined") or []
        if answer.type == "unanswerable" and quarantine_hit(answer.reason, quarantined):
            # The shop has that data; only its mapping failed. Not knowing is not "absent".
            trace["quarantine_abstain"] = answer.reason
            trace["abstain_reason"] = "quarantined"
            return Answer.abstain(), trace
        return answer, trace

    def _answer(self, question: Question, workdir: Path) -> tuple[Answer, dict[str, Any]]:
        trace: dict[str, Any] = {
            "system": self.name,
            "timings": {},
            "warnings": [],
            "abstain_reason": None,
            "mapping_fingerprint": None,
            "parse_attempts": [],
            "spec": None,
            "ext_family": None,
            "resolved_ranges": [],
            "coverage": [],
            "sql": [],
        }
        wall_t0 = time.perf_counter()
        written = spell_day_words(spell_month_abbrev(expand_short_years(question.question)))
        if written != question.question:
            trace["question_rewritten"] = written
            question = question.model_copy(update={"question": written})
        try:
            split, business_id = _split_and_business(workdir)
            term = self._defined_term(split, question.question, trace)
            # A term the rulebook defines as a count is not an opinion ("trung thành nhất").
            if settings.subjective_check and term is None:
                p_subjective = subjective_probability(question.question, self.client)
                trace["subjective_p"] = round(p_subjective, 4)
                if p_subjective >= settings.subjective_threshold:
                    trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
                    return Answer.unanswerable("asks for an opinion"), trace
            bundle = self._bundle_for(split, business_id)
            if settings.untelex and bundle.context is not None:
                plain = untelex(question.question, bundle.product_words)
                if plain != question.question:
                    trace["question_rewritten"] = plain
                    question = question.model_copy(update={"question": plain})
            trace["warnings"] = list(bundle.warnings)
            trace["mapping_fingerprint"] = bundle.mapping_fingerprint
            if bundle.unsplit_addon_cells:
                trace["unsplit_addon_cells"] = bundle.unsplit_addon_cells
            if bundle.mapping is not None and bundle.mapping.quarantined:
                trace["quarantined"] = list(bundle.mapping.quarantined)
            trace["rulebook_sha256"] = bundle.rulebook_sha256
            trace["rule_notes_n"] = len(bundle.rule_notes)
            if bundle.mapping_failed or bundle.engine is None or bundle.context is None:
                trace["abstain_reason"] = "mapping_failed"
                trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
                return Answer.abstain(), trace
            if settings.agent_only:
                trace["abstain_reason"] = "agent_only"
                answer = self._answer_via_agent(question, bundle, trace, force=True)
                trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
                return answer, trace

            if term is not None:
                ranked = self._answer_via_rank(question, term, bundle, trace, wall_t0)
                if ranked is not None:
                    return ranked
            base_trace = copy.deepcopy(trace)
            if settings.parse_thinking == "always":
                trace["parse_thinking"] = True
                return self._parse_and_answer(
                    question, bundle, trace, wall_t0, ThinkingClient(self.client)
                )
            answer, trace = self._parse_and_answer(question, bundle, trace, wall_t0, self.client)
            reason = trace.get("abstain_reason")
            if (
                settings.parse_thinking == "retry"
                and answer.type == "abstain"
                and reason in _THINKING_RETRY_REASONS
            ):
                retry_trace = copy.deepcopy(base_trace)
                retry_trace["parse_thinking"] = True
                retry_trace["fast_pass"] = {
                    "abstain_reason": reason,
                    "ext_family": trace.get("ext_family"),
                    "total_s": trace["timings"].get("total_s"),
                }
                try:
                    answer, trace = self._parse_and_answer(
                        question, bundle, retry_trace, wall_t0, ThinkingClient(self.client)
                    )
                except Exception as exc:  # noqa: BLE001 — keep the fast-pass abstain
                    # A slow or failed thinking call must not turn into llm_unavailable
                    # (predict would rerun the whole question).
                    trace["thinking_error"] = f"{type(exc).__name__}: {exc}"
                    return answer, trace
            if (
                settings.plain_retry
                and answer.type == "abstain"
                and trace.get("abstain_reason") in _THINKING_RETRY_REASONS
            ):
                answer, trace = self._answer_via_plain(
                    question, bundle, base_trace, answer, trace, wall_t0
                )
            if answer.type == "abstain" and settings.unit_terms:
                answer, trace = self._answer_via_unit(
                    question, split, bundle, answer, trace, wall_t0
                )
            if answer.type == "abstain" and settings.attribute_path:
                answer, trace = self._answer_via_attributes(
                    question, split, bundle, answer, trace, wall_t0
                )
            if answer.type == "abstain" and settings.missing_group_check:
                products = bundle.context.product_names if bundle.context else []
                group = asked_product_group(question.question, self.client, products)
                trace["asked_product_group"] = group
                categories = bundle.context.categories if bundle.context else []
                if group and group_is_unrecorded(group, categories, bundle.kind_values):
                    answer = Answer.unanswerable("the shop records no product groups")
                    trace["abstain_reason"] = None
                    trace["unanswerable_reason"] = answer.reason
            if answer.type == "abstain" and settings.missing_attribute_check:
                answer = self._missing_attribute(question, bundle, answer, trace)
            if answer.type != "abstain" and settings.new_term_gate:
                row = self._new_term(split, question.question, trace)
                if row is not None:
                    # The fixed pipeline was not built for this definition.
                    trace["new_term"] = row.name
                    trace["new_term_held"] = answer.model_dump(mode="json")
                    trace["abstain_reason"] = "new_term"
                    answer = Answer.abstain()
            if answer.type == "abstain" and settings.agent_fallback:
                answer = self._answer_via_agent(question, bundle, trace)
            return answer, trace
        except LLMUnavailable as exc:
            # Infrastructure, not the system's judgement. Nothing is cached for the shop,
            # so the next question retries the mapping.
            trace["abstain_reason"] = LLM_UNAVAILABLE
            trace["error"] = str(exc)
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace
        except Exception as exc:  # noqa: BLE001 — never crash an evaluation run
            trace["abstain_reason"] = f"{type(exc).__name__}: {exc}"
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace

    def _answer_via_agent(
        self,
        question: Question,
        bundle: _BusinessBundle,
        trace: dict[str, Any],
        force: bool = False,
    ) -> Answer:
        """Agent fallback for parse / coverage abstains; the abstain stays otherwise."""
        reason = str(trace.get("abstain_reason") or "")
        if bundle.connection is None or not force and not any(
            reason == r or reason.startswith(r + ":") for r in settings.agent_reasons
        ):
            return Answer.abstain()
        from datamate.agent import AgentContext, answer_with_agent

        client = ThinkingClient(self.client) if settings.agent_thinking else self.client
        t0 = time.perf_counter()
        try:
            ctx = AgentContext(
                connection=bundle.connection,
                rules=bundle.rules,
                calendar=bundle.calendar,
                rule_rows=list(bundle.rule_notes),
                readme=bundle.readme_text,
                raw_tables=list(bundle.raw_tables),
                brief=self._agent_brief(bundle, client) if settings.agent_brief else "",
                views=self._agent_views(bundle, client) if settings.agent_views else [],
            )
            answer, agent_trace = answer_with_agent(
                question.question,
                question.as_of_date,
                ctx,
                client,
                max_steps=settings.agent_max_steps,
                budget_tokens=settings.agent_budget_tokens,
                judge_threshold=settings.agent_judge_threshold,
                allow_unanswerable=settings.agent_unanswerable,
                strategies=tuple(settings.agent_strategies),
                min_votes=settings.agent_min_votes,
            )
        except LLMUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 — the pipeline's abstain stands
            trace["agent_error"] = f"{type(exc).__name__}: {exc}"
            return Answer.abstain()
        trace["timings"]["agent_s"] = round(time.perf_counter() - t0, 6)
        trace["agent"] = agent_trace
        if ctx.views:
            trace["agent_views"] = [v.name for v in ctx.views]
        if answer.type != "abstain":
            trace["agent_from"] = reason
            trace["abstain_reason"] = None
            if answer.type == "unanswerable":
                trace["unanswerable_reason"] = answer.reason
        return answer

    def _agent_brief(self, bundle: _BusinessBundle, client: Any) -> str:
        """The shop brief, made once per shop (other questions of the shop wait for it)."""
        with bundle.brief_lock:
            if bundle.agent_brief is None:
                from datamate.agent.brief import make_brief

                assert bundle.connection is not None
                bundle.agent_brief = make_brief(
                    bundle.connection,
                    bundle.rules,
                    list(bundle.raw_tables),
                    bundle.readme_text,
                    list(bundle.rule_notes),
                    client,
                )
            return bundle.agent_brief

    def _agent_views(self, bundle: _BusinessBundle, client: Any) -> list[Any]:
        """The shop's checked metric views, made once per shop."""
        with bundle.brief_lock:
            if bundle.agent_views is None:
                from datamate.agent.views import build_views

                assert bundle.connection is not None
                bundle.agent_views = build_views(
                    bundle.connection,
                    bundle.rules,
                    list(bundle.raw_tables),
                    bundle.readme_text,
                    list(bundle.rule_notes),
                    client,
                )
            return bundle.agent_views

    def _parse_and_answer(
        self,
        question: Question,
        bundle: _BusinessBundle,
        trace: dict[str, Any],
        wall_t0: float,
        parse_client: Any,
    ) -> tuple[Answer, dict[str, Any]]:
        """Parse (main, then ext) with `parse_client` and compute. Mapping and verifier
        calls keep the shared client."""
        assert bundle.engine is not None and bundle.context is not None
        parse_t0 = time.perf_counter()
        parsed = parse_question(
            question.question,
            bundle.context,
            parse_client,
            bundle.rules,
            bundle.calendar,
            question.as_of_date,
        )
        trace["timings"]["parse_s"] = round(time.perf_counter() - parse_t0, 6)
        trace["parse_attempts"] = [_attempt_dict(item) for item in parsed.attempts]
        if parsed.period_adjudicated:
            trace["period_adjudicated"] = True
        if parsed.spec is None:
            # Extension parser only when every main attempt is out of scope.
            if parsed.reason == "out_of_scope":
                return self._answer_via_ext(
                    question, bundle, trace, wall_t0, parse_t0, parse_client
                )
            trace["abstain_reason"] = parsed.reason or "parse_error"
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace

        trace["spec"] = parsed.spec.model_dump(mode="json")
        held = _filter_held_by_term(question.question, parsed.spec, bundle.rule_notes)
        if held is not None:
            # A rulebook term holds the filter words ("thu máy cũ"): the question is about
            # that term, which the metric spec does not express.
            trace["abstain_reason"] = f"filter_inside_rule_term:{held}"
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace
        engine_t0 = time.perf_counter()
        try:
            with bundle.lock:
                details = _engine_details(bundle.engine, parsed.spec, question.as_of_date)
                answer = bundle.engine.answer(parsed.spec, question.as_of_date)
        except RuleUnsupported as exc:
            trace["abstain_reason"] = f"rule_unsupported:{exc.knob}"
            trace["timings"]["engine_s"] = round(time.perf_counter() - engine_t0, 6)
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace
        trace["timings"]["engine_s"] = round(time.perf_counter() - engine_t0, 6)
        trace["resolved_ranges"] = details["resolved_ranges"]
        trace["coverage"] = details["coverage"]
        trace["sql"] = details["sql"]
        if answer.type == "abstain":
            trace["abstain_reason"] = "engine_abstain"
        elif answer.type == "unanswerable":
            trace["abstain_reason"] = None
            trace["unanswerable_reason"] = answer.reason
        trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
        return answer, trace

    def _answer_via_ext(
        self,
        question: Question,
        bundle: _BusinessBundle,
        trace: dict[str, Any],
        wall_t0: float,
        parse_t0: float,
        parse_client: Any,
    ) -> tuple[Answer, dict[str, Any]]:
        assert bundle.engine is not None and bundle.context is not None
        ext_t0 = time.perf_counter()
        ext = None
        if settings.event_path:
            with bundle.lock:
                has_log = has_event_log(bundle.engine)
            if has_log:
                # Shops with a delivery log: event questions first, everything else goes
                # on to the unchanged extension parser.
                event = parse_event_question(
                    question.question,
                    parse_client,
                    bundle.rules,
                    bundle.calendar,
                    question.as_of_date,
                )
                trace["event_parse_attempts"] = [_attempt_dict(item) for item in event.attempts]
                if event.spec is not None:
                    ext = event
        if ext is None:
            ext = parse_ext_question(
                question.question,
                bundle.context,
                parse_client,
                bundle.rules,
                bundle.calendar,
                question.as_of_date,
            )
        trace["timings"]["ext_parse_s"] = round(time.perf_counter() - ext_t0, 6)
        trace["timings"]["parse_s"] = round(time.perf_counter() - parse_t0, 6)
        trace["ext_parse_attempts"] = [_attempt_dict(item) for item in ext.attempts]
        if ext.third_vote is not None:
            trace["ext_third_vote"] = ext.third_vote
        if ext.spec is None:
            trace["ext_family"] = None
            if settings.enable_plan_path and (ext.reason or "out_of_scope") == "out_of_scope":
                return self._answer_via_plan(question, bundle, trace, wall_t0)
            trace["abstain_reason"] = ext.reason or "out_of_scope"
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace
        family = ext.spec.family
        trace["ext_family"] = family
        if family == "none" or family not in settings.enabled_families:
            if settings.enable_plan_path and family == "none":
                return self._answer_via_plan(question, bundle, trace, wall_t0)
            trace["abstain_reason"] = "out_of_scope"
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace
        trace["spec"] = ext.spec.model_dump(mode="json")
        verify_t0 = time.perf_counter()
        product = getattr(ext.spec, "product", None)
        product_unit = None
        customer_who = None
        debt_meta = None
        _debt_families = {
            "debt_total",
            "top_debtors",
            "debt_aging",
            "debt_added",
            "debt_collected",
            "customer_debt_flow",
        }
        if family == "qty_sold" and not product and not getattr(ext.spec, "base_unit", None):
            with bundle.lock:
                product_unit = selection_unit(
                    bundle.engine, getattr(ext.spec, "size", None), getattr(ext.spec, "category", None)
                )
        if product or family in {"customers_min_orders", "top_customers"} | _debt_families:
            with bundle.lock:
                if product:
                    product_unit = product_base_unit(bundle.engine, product)
                if family in {"customers_min_orders", "top_customers"}:
                    from datamate.metrics.ext_families import customer_who_phrase

                    customer_who = customer_who_phrase(bundle.engine)
                if family in _debt_families:
                    from datamate.metrics.ext_families import debt_describe_meta
                    from datamate.timeres.periods import resolve as resolve_period

                    as_of_day = None
                    date_expr = getattr(ext.spec, "date", None)
                    if date_expr is not None:
                        try:
                            window = resolve_period(
                                date_expr,
                                question.as_of_date,
                                bundle.rules,
                                bundle.calendar,
                            )
                            if window.start == window.end:
                                as_of_day = window.start
                        except Exception:  # noqa: BLE001
                            as_of_day = None
                    debt_meta = debt_describe_meta(bundle.engine, as_of_day)
        p_yes, description = verify_ext_spec(
            question.question,
            ext.spec,
            self.client,
            bundle.rules,
            bundle.calendar,
            question.as_of_date,
            product_unit=product_unit,
            customer_who=customer_who,
            debt_meta=debt_meta,
            size_word=_size_word(ext.spec, bundle.context.product_names),
        )
        trace["timings"]["ext_verify_s"] = round(time.perf_counter() - verify_t0, 6)
        trace["ext_verify_p"] = round(p_yes, 4)
        trace["ext_verify_description"] = description
        trace["ext_split_vote"] = ext.split_vote
        trace["ext_period_adjudicated"] = ext.period_adjudicated
        # A tie-broken spec gets the same stricter bar as a split vote.
        threshold = (
            settings.ext_verify_threshold_split
            if ext.split_vote or ext.period_adjudicated
            else settings.ext_verify_threshold
        )
        if p_yes < threshold:
            trace["abstain_reason"] = "ext_verify_low"
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace
        engine_t0 = time.perf_counter()
        try:
            with bundle.lock:
                answer = bundle.engine.answer_ext(ext.spec, question.as_of_date)
        except RuleUnsupported as exc:
            trace["abstain_reason"] = f"rule_unsupported:{exc.knob}"
            trace["timings"]["engine_s"] = round(time.perf_counter() - engine_t0, 6)
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace
        trace["timings"]["engine_s"] = round(time.perf_counter() - engine_t0, 6)
        # Logged for ext_threshold.py when the run uses a low threshold.
        trace["ext_answer"] = answer.model_dump(mode="json")
        if answer.type == "abstain":
            trace["abstain_reason"] = "engine_abstain"
        elif answer.type == "unanswerable":
            trace["abstain_reason"] = None
            trace["unanswerable_reason"] = answer.reason
        trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
        return answer, trace

    def _answer_via_plan(
        self,
        question: Question,
        bundle: _BusinessBundle,
        trace: dict[str, Any],
        wall_t0: float,
    ) -> tuple[Answer, dict[str, Any]]:
        """E3: compose a QueryPlan when main + ext are both out of scope."""
        assert bundle.engine is not None and bundle.context is not None
        from datamate.query.plan.describe import describe_plan
        from datamate.query.plan.execute import try_answer_plan
        from datamate.query.plan.parse import parse_plan_question

        trace["ext_family"] = "plan"
        plan_t0 = time.perf_counter()
        parsed = parse_plan_question(
            question.question,
            bundle.context,
            self.client,
            bundle.rules,
            bundle.calendar,
            question.as_of_date,
            list(bundle.rule_notes),
        )
        trace["timings"]["plan_parse_s"] = round(time.perf_counter() - plan_t0, 6)
        trace["plan_selected_notes"] = list(parsed.selected_note_ids)
        if parsed.notes_error is not None:
            trace["plan_notes_error"] = parsed.notes_error
        trace["plan_parse_attempts"] = [_attempt_dict(item) for item in parsed.attempts]
        if parsed.plan is None:
            trace["abstain_reason"] = parsed.reason or "plan_parse_error"
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace

        trace["plan"] = parsed.plan.model_dump(mode="json")
        description = describe_plan(parsed.plan, question.as_of_date, bundle.rules, bundle.calendar)
        verify_t0 = time.perf_counter()
        p_yes = verify_description(question.question, description, self.client)
        trace["timings"]["plan_verify_s"] = round(time.perf_counter() - verify_t0, 6)
        trace["plan_verify_p"] = round(p_yes, 4)
        trace["plan_verify_description"] = description
        if p_yes < settings.plan_verify_threshold:
            trace["abstain_reason"] = "plan_verify_low"
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace

        engine_t0 = time.perf_counter()
        with bundle.lock:
            answer, compiled, err = try_answer_plan(parsed.plan, bundle.engine, question.as_of_date)
        trace["timings"]["plan_engine_s"] = round(time.perf_counter() - engine_t0, 6)
        if compiled is not None:
            trace["plan_sql"] = compiled.sql
            trace["plan_answer_type"] = compiled.answer_type
        if err is not None:
            trace["abstain_reason"] = err
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return Answer.abstain(), trace
        if answer.type == "abstain":
            trace["abstain_reason"] = "plan_engine_abstain"
        elif answer.type == "unanswerable":
            trace["abstain_reason"] = None
            trace["unanswerable_reason"] = answer.reason
        else:
            trace["abstain_reason"] = None
        trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
        return answer, trace

    def _new_term(self, split: str, question: str, trace: dict[str, Any]) -> RuleRow | None:
        """The rule row new to the pipeline (rules/known.py) that the question asks about."""
        from datamate.rules.known import new_rows

        with self._ranking_rows_lock:
            rows = self._new_rows_by_split.get(split)
            if rows is None:
                rows = new_rows(list(self._rulebook_for(split).notes))
                self._new_rows_by_split[split] = rows
        if not rows:
            return None
        term, asked = match_defined_term(question, rows, self.client)
        if asked:
            trace["new_term_asked"] = asked
        return term

    def _defined_term(self, split: str, question: str, trace: dict[str, Any]) -> RuleRow | None:
        """The rulebook ranking term the question asks about, if any."""
        if not settings.defined_term_check:
            return None
        # One classification per split; other questions wait instead of repeating it.
        with self._ranking_rows_lock:
            rows = self._ranking_rows_by_split.get(split)
            if rows is None:
                rows = ranking_rows(list(self._rulebook_for(split).notes), self.client)
                self._ranking_rows_by_split[split] = rows
        term, asked = match_defined_term(question, rows, self.client)
        if asked:
            trace["defined_term_asked"] = asked
        if term is not None:
            trace["defined_term"] = term.name
        return term

    def _answer_via_rank(
        self,
        question: Question,
        term: RuleRow,
        bundle: _BusinessBundle,
        trace: dict[str, Any],
        wall_t0: float,
    ) -> tuple[Answer, dict[str, Any]] | None:
        """Rank block for a rulebook term; None when the term does not fit it."""
        assert bundle.engine is not None and bundle.context is not None
        rank_t0 = time.perf_counter()
        parsed = parse_rank_question(
            question.question,
            term,
            bundle.context,
            self.client,
            bundle.rules,
            bundle.calendar,
            question.as_of_date,
        )
        trace["timings"]["rank_parse_s"] = round(time.perf_counter() - rank_t0, 6)
        trace["rank_parse_raw"] = parsed.raw
        if parsed.reason == "rank_none":
            return None
        trace["ext_family"] = "rank"

        def done(answer: Answer, reason: str | None) -> tuple[Answer, dict[str, Any]]:
            trace["abstain_reason"] = reason
            if answer.type == "unanswerable":
                trace["unanswerable_reason"] = answer.reason
            trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
            return answer, trace

        if parsed.spec is None:
            trace["rank_parse_errors"] = parsed.errors
            return done(Answer.abstain(), parsed.reason)
        trace["spec"] = parsed.spec.model_dump(mode="json")
        customer_who = None
        if parsed.spec.entity == "customer":
            from datamate.metrics.ext_families import customer_who_phrase

            with bundle.lock:
                customer_who = customer_who_phrase(bundle.engine)
        description = describe_rank(
            parsed.spec, question.as_of_date, bundle.rules, bundle.calendar, customer_who
        )
        asked = f"{question.question}\n(Rulebook: {term.name} = {term.text})"
        p_yes = verify_description(asked, description, self.client)
        trace["rank_verify_p"] = round(p_yes, 4)
        trace["rank_verify_description"] = description
        if p_yes < settings.rank_verify_threshold:
            return done(Answer.abstain(), "rank_verify_low")
        engine_t0 = time.perf_counter()
        with bundle.lock:
            answer = answer_rank(bundle.engine, parsed.spec, question.as_of_date)
        trace["timings"]["engine_s"] = round(time.perf_counter() - engine_t0, 6)
        return done(answer, "engine_abstain" if answer.type == "abstain" else None)

    def _missing_attribute(
        self,
        question: Question,
        bundle: _BusinessBundle,
        answer: Answer,
        trace: dict[str, Any],
    ) -> Answer:
        """Unanswerable when the asked customer attribute is recorded nowhere."""
        asked = asked_customer_attribute(question.question, self.client)
        trace["asked_customer_attribute"] = None if asked is None else asked.__dict__
        if asked is None:
            return answer
        with bundle.lock:
            if bundle.raw_columns is None:
                bundle.raw_columns = column_values(bundle.raw_tables)
            columns = bundle.raw_columns
        if value_recorded(asked.value, columns):
            trace["customer_attribute_recorded"] = "value"
            return answer
        p_column = attribute_column_p(asked.attribute, columns, self.client)
        trace["customer_attribute_column_p"] = round(p_column, 4)
        if p_column >= settings.missing_attribute_max_p:
            return answer
        trace["abstain_reason"] = None
        trace["unanswerable_reason"] = "the shop records no such customer attribute"
        return Answer.unanswerable("the shop records no such customer attribute")

    def _answer_via_plain(
        self,
        question: Question,
        bundle: _BusinessBundle,
        base_trace: dict[str, Any],
        answer: Answer,
        trace: dict[str, Any],
        wall_t0: float,
    ) -> tuple[Answer, dict[str, Any]]:
        """Parse once more from the question written in plain Vietnamese."""
        products = bundle.context.product_names if bundle.context else []
        plain = plain_question(question.question, self.client, products)
        trace["plain_question"] = plain
        if plain is None:
            return answer, trace
        retry_trace = copy.deepcopy(base_trace)
        retry_trace["plain_question"] = plain
        retry_trace["plain_from"] = {
            "abstain_reason": trace.get("abstain_reason"),
            "ext_family": trace.get("ext_family"),
        }
        rewritten = question.model_copy(update={"question": plain})
        new_answer, new_trace = self._parse_and_answer(
            rewritten, bundle, retry_trace, wall_t0, self.client
        )
        if new_answer.type == "abstain":
            trace["plain_abstain_reason"] = new_trace.get("abstain_reason")
            return answer, trace
        return new_answer, new_trace

    def _answer_via_unit(
        self,
        question: Question,
        split: str,
        bundle: _BusinessBundle,
        abstained: Answer,
        trace: dict[str, Any],
        wall_t0: float,
    ) -> tuple[Answer, dict[str, Any]]:
        """After an abstain: count the shop's record unit when the rulebook names it."""
        assert bundle.engine is not None
        with self._ranking_rows_lock:
            rows = self._unit_rows_by_split.get(split)
            if rows is None:
                rows = unit_rows(list(self._rulebook_for(split).notes), self.client)
                self._unit_rows_by_split[split] = rows
        term, asked = match_unit_term(question.question, rows, self.client)
        if asked:
            trace["unit_term_asked"] = asked
        if term is None:
            return abstained, trace
        parsed = parse_unit_question(
            question.question,
            term,
            self.client,
            bundle.rules,
            bundle.calendar,
            question.as_of_date,
        )
        trace["unit_parse_attempts"] = [_attempt_dict(item) for item in parsed.attempts]
        if parsed.spec is None:
            trace["unit_reason"] = parsed.reason
            return abstained, trace
        description = describe_unit(
            parsed.spec, term, question.as_of_date, bundle.rules, bundle.calendar
        )
        asked_text = f"{question.question}\n(Rulebook: {term.name} = {term.text})"
        p_yes = verify_description(asked_text, description, self.client)
        trace["unit_verify_p"] = round(p_yes, 4)
        trace["unit_verify_description"] = description
        if p_yes < settings.rank_verify_threshold:
            trace["unit_reason"] = "unit_verify_low"
            return abstained, trace
        with bundle.lock:
            answer = answer_unit(bundle.engine, parsed.spec, question.as_of_date)
        if answer.type == "abstain":
            trace["unit_reason"] = "engine_abstain"
            return abstained, trace
        trace["ext_family"] = "unit"
        trace["spec"] = parsed.spec.model_dump(mode="json")
        trace["abstain_reason"] = None
        if answer.type == "unanswerable":
            trace["unanswerable_reason"] = answer.reason
        trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
        return answer, trace

    def _answer_via_attributes(
        self,
        question: Question,
        split: str,
        bundle: _BusinessBundle,
        abstained: Answer,
        trace: dict[str, Any],
        wall_t0: float,
    ) -> tuple[Answer, dict[str, Any]]:
        """After an abstain: filter, count or share the records by the book's text columns."""
        assert bundle.engine is not None
        with bundle.lock:
            attributes = shop_attributes(bundle.engine, bundle.attribute_docs)
        if not attributes:
            return abstained, trace
        rows = related_rows(question.question, list(self._rulebook_for(split).notes))
        parsed = parse_attr_question(
            question.question,
            attributes,
            rows,
            self.client,
            bundle.rules,
            bundle.calendar,
            question.as_of_date,
        )
        trace["attr_parse_attempts"] = [_attempt_dict(item) for item in parsed.attempts]
        if parsed.spec is None:
            trace["attr_reason"] = parsed.reason
            return abstained, trace
        description = describe_attr(parsed.spec, question.as_of_date, bundle.rules, bundle.calendar)
        rules_text = "".join(f"\n(Rulebook: {row.name} = {row.text})" for row in rows)
        p_yes = verify_description(question.question + rules_text, description, self.client)
        trace["attr_verify_p"] = round(p_yes, 4)
        trace["attr_verify_description"] = description
        if p_yes < settings.rank_verify_threshold:
            trace["attr_reason"] = "attr_verify_low"
            return abstained, trace
        with bundle.lock:
            answer = answer_attr(bundle.engine, parsed.spec, question.as_of_date)
        if answer.type == "abstain":
            trace["attr_reason"] = "engine_abstain"
            return abstained, trace
        trace["ext_family"] = "attr"
        trace["spec"] = parsed.spec.model_dump(mode="json")
        trace["abstain_reason"] = None
        if answer.type == "unanswerable":
            trace["unanswerable_reason"] = answer.reason
        trace["timings"]["total_s"] = round(time.perf_counter() - wall_t0, 6)
        return answer, trace

    def _rulebook_for(self, split: str) -> RulebookConfig:
        with self._rulebook_lock:
            cached = self._rulebook_by_split.get(split)
            if cached is not None:
                return cached
            warnings: list[str] = []
            cfg = load_split_rulebook(split, self.client, warnings_out=warnings)
            # Preserve load warnings on the config object for the first bundle.
            if warnings and not cfg.warnings:
                cfg.warnings.extend(warnings)
            self._rulebook_by_split[split] = cfg
            return cfg

    def _bundle_for(self, split: str, business_id: str) -> _BusinessBundle:
        key = (split, business_id)
        with self._build_locks_guard:
            build_lock = self._build_locks.setdefault(key, threading.Lock())
        with build_lock:
            cached = self._by_business.get(key)
            if cached is not None:
                return cached
            return self._build_bundle(split, business_id)

    def _build_bundle(self, split: str, business_id: str) -> _BusinessBundle:
        key = (split, business_id)

        map_t0 = time.perf_counter()
        warnings: list[str] = []
        rulebook = self._rulebook_for(split)
        rules = rulebook.rules
        warnings.extend(rulebook.warnings)
        unsupported = frozenset(rulebook.unsupported)
        calendar = load_calendar(split)
        raw = load_business_cached(split, business_id)
        profile = profile_business(raw)
        mapping = self.mapping_provider(split, business_id, raw, profile, self.client)
        mapping_s = round(time.perf_counter() - map_t0, 6)

        if mapping is None:
            bundle = _BusinessBundle(
                mapping=None,
                mapping_fingerprint=None,
                engine=None,
                context=None,
                connection=None,
                rules=rules,
                calendar=calendar,
                warnings=[*warnings, f"mapping_s={mapping_s}"],
                mapping_failed=True,
                rule_notes=list(rulebook.notes),
                unsupported_knobs=unsupported,
                rulebook_sha256=rulebook.rulebook_sha256,
            )
            self._by_business[key] = bundle
            return bundle

        db_path, report = load_or_build_canonical(split, business_id, mapping)
        connection = duckdb.connect(str(db_path), read_only=True)
        data_start = report.integrity.min_order_date
        data_end = mapping.data_end_date or report.integrity.max_order_date
        engine = MetricEngine(
            connection,
            rules,
            calendar,
            data_start,
            data_end,
            unsupported_knobs=unsupported,
        )
        context = load_shop_context(connection)
        bundle = _BusinessBundle(
            mapping=mapping,
            mapping_fingerprint=mapping_fingerprint(mapping),
            engine=engine,
            context=context,
            connection=connection,
            rules=rules,
            calendar=calendar,
            warnings=[*warnings, f"mapping_s={mapping_s}"],
            mapping_failed=False,
            rule_notes=list(rulebook.notes),
            unsupported_knobs=unsupported,
            rulebook_sha256=rulebook.rulebook_sha256,
            attribute_docs=readme_column_docs(profile.readme_text),
            kind_values=kind_values(raw.tables),
            raw_tables=list(raw.tables),
            unsplit_addon_cells=int(report.conflicts.get("unsplit_addon_cells", 0)),
            readme_text=profile.readme_text,
        )
        self._by_business[key] = bundle
        return bundle


def _split_and_business(workdir: Path) -> tuple[str, str]:
    resolved = workdir.resolve()
    if resolved.parent.name != "data":
        raise ValueError(
            f"workdir must be <split>/data/<business_id>; got parent={resolved.parent.name!r}"
        )
    return resolved.parent.parent.name, resolved.name


def _attempt_dict(attempt: ParseAttempt) -> dict[str, Any]:
    out: dict[str, Any] = {
        "few_shot_set": attempt.few_shot_set,
        "raw_json": attempt.raw_json,
        "error": attempt.error,
        "few_shots_dropped": attempt.few_shots_dropped,
    }
    if attempt.few_shots_kept is not None:
        out["few_shots_kept"] = attempt.few_shots_kept
    return out


def _metric_queries(spec: QuerySpec) -> list[MetricQuery]:
    if isinstance(spec, ValueQuery):
        return [spec.query]
    if isinstance(spec, CompareQuery):
        return [spec.a, spec.b]
    if isinstance(spec, MultiQuery):
        return list(spec.queries)
    if isinstance(spec, SeriesQuery):
        return [
            MetricQuery(metric=spec.metric, period=period, filters=spec.filters)
            for period in spec.periods
        ]
    if isinstance(spec, TrendQuery):
        return [
            MetricQuery(metric=spec.metric, period=period, filters=spec.filters)
            for period in spec.periods
        ]
    if isinstance(spec, ArgMaxQuery):
        return [MetricQuery(metric=spec.metric, period=spec.period, filters=spec.filters)]
    return []


def _engine_details(engine: MetricEngine, spec: QuerySpec, as_of: Any) -> dict[str, list[Any]]:
    ranges: list[dict[str, Any]] = []
    coverages: list[str] = []
    sqls: list[str] = []
    for query in _metric_queries(spec):
        found = engine.compute(query, as_of)
        ranges.append(
            {
                "start": found.range.start.isoformat(),
                "end": found.range.end.isoformat(),
            }
        )
        coverages.append(found.coverage)
        sqls.append(found.sql)
    return {"resolved_ranges": ranges, "coverage": coverages, "sql": sqls}


def _size_word(spec: Any, product_names: list[str]) -> bool:
    """True when the spec's size is written as a word in this shop ("size XL")."""
    from datamate.query.sizes import shop_sizes

    size = getattr(spec, "size", None)
    return bool(size) and shop_sizes(product_names).get(size) == "word"


def quarantine_hit(reason: str | None, quarantined: list[str]) -> bool:
    """True when an unanswerable reason ("shop does not record X") names a quarantined
    field ("orders.payment_method") or something of a quarantined entity ("debts")."""
    if not reason or not quarantined:
        return False
    what = reason.removeprefix("shop does not record ").strip()
    for item in quarantined:
        entity, _, field_name = item.partition(".")
        if what == item or (field_name and what == field_name):
            return True
        if not field_name and (what == entity or what.startswith(f"{entity}.")):
            return True
    return False


def _filter_held_by_term(question: str, spec: Any, rule_notes: list[Any]) -> str | None:
    """The rulebook term name when a category or product filter of the spec is words of
    that term in the question."""
    from datamate.query.grounding import filter_inside_term

    names = [str(getattr(row, "name", "")) for row in rule_notes]
    filters = [getattr(q, "filters", None) for q in _spec_queries(spec)]
    for flt in filters:
        if flt is None:
            continue
        for value in [*(flt.category or []), *(flt.product or [])]:
            held = filter_inside_term(question, value, names)
            if held is not None:
                return held
    return None


def _spec_queries(spec: Any) -> list[Any]:
    """Metric queries inside a main spec (value, compare and multi kinds)."""
    out = []
    for name in ("query", "a", "b"):
        part = getattr(spec, name, None)
        if part is not None:
            out.append(part)
    out.extend(getattr(spec, "queries", None) or [])
    return out


# Families whose numbers depend on which product each line is.
_PER_PRODUCT_FAMILIES = frozenset(
    {
        "qty_sold",
        "top_products",
        "unsold_products",
        "products_in_min_orders",
        "price_on_date",
        "price_increase_effect",
        "unit",
        "rank",
    }
)


def _per_product(trace: dict[str, Any]) -> bool:
    """True when the answer was computed per product or per product group."""
    if trace.get("ext_family") in _PER_PRODUCT_FAMILIES:
        return True
    spec = trace.get("spec")
    if not isinstance(spec, dict):
        return False
    if spec.get("entity") == "product" or spec.get("by") in {"qty_base", "revenue", "gross_profit"}:
        return True
    parts = [spec.get(k) for k in ("query", "a", "b") if isinstance(spec.get(k), dict)]
    parts += [q for q in spec.get("queries") or [] if isinstance(q, dict)]
    for part in parts:
        flt = part.get("filters") or {}
        if flt.get("product") or flt.get("category"):
            return True
    return False


def selection_unit(engine: Any, size: str | None, category: str | None) -> str | None:
    """The one unit the lines of a size and/or product group are sold in ("ly",
    "chiếc"), or None when they differ or nothing selects lines."""
    from datamate.query.sizes import name_has_size

    if not size and not category:
        return None
    rows = engine.con.execute(
        "SELECT DISTINCT l.product_name, l.unit, p.category FROM order_lines l "
        "LEFT JOIN products p ON p.product_key = l.product_key WHERE l.product_name IS NOT NULL"
    ).fetchall()
    units = {
        str(unit)
        for name, unit, group in rows
        if unit is not None
        and (not size or name_has_size(str(name), size))
        and (not category or (group is not None and str(group).casefold() == category.casefold()))
    }
    return units.pop() if len(units) == 1 else None
