"""Fallback agent: the model explores the shop's database with read-only SQL.

Runs only on questions the fixed pipeline abstained on. Each run is a short loop of JSON
actions (run a query, read a rule row, answer). The answer is the result of the run's own
final SQL, converted to the asked type by code. Two runs with different prompt layouts
must give the same answer, otherwise the question stays abstained.
"""

from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import duckdb

from datamate.agent.tools import (
    _STRING,
    AgentDB,
    SqlRejected,
    SqlResult,
    date_lines,
    cited_rule,
    find_rule,
    plain_value,
    render_result,
    rule_text,
)
from datamate.agent.views import view_sql_note, views_block
from datamate.query.defined_terms import related_rows
from datamate.rules.model import RuleConfig
from datamate.rules.parse_rulebook import RuleRow
from datamate.scoring.answer import Answer
from datamate.scoring.scorer import normalise_string
from datamate.timeres import LunarCalendar

ANSWER_TYPES = ("number", "percent", "date", "boolean", "string", "list", "table")

ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "thought": {"type": "string"},
        "action": {"type": "string", "enum": ["sql", "rule", "answer", "unanswerable", "abstain"]},
        "sql": {"type": "string"},
        "rule": {"type": "string"},
        "answer_type": {"type": "string", "enum": [*ANSWER_TYPES, "none"]},
        "reason": {"type": "string"},
    },
    "required": ["thought", "action", "sql", "rule", "answer_type", "reason"],
    "additionalProperties": False,
}

_INSTRUCTIONS = """\
You answer one question about a Vietnamese shop's records. The records are in a DuckDB
database (described below). Work step by step; each turn output ONE JSON action:
- "sql": run one read-only SELECT (DuckDB SQL) in "sql"; you get the first rows back.
- "rule": read the full text of one rulebook row; put its name in "rule".
- "answer": put in "sql" the SELECT whose result IS the answer, in "answer_type" its type,
  in "rule" the name of the rulebook row that defines what the question asks. The answer
  SQL is ONE self-contained query that computes the answer from the tables (use WITH or
  subqueries); never paste numbers, keys or names copied from earlier results.
- "unanswerable": the shop's records hold nothing that could answer it (say why in "reason").
- "abstain": you are not sure.
Keep "thought" to one or two sentences. Unused fields are "" (answer_type "none").

Rules:
- The rulebook decides every definition. Revenue, order counts, best sellers and averages
  use sales_lines / sales_orders, which already apply the rulebook's status rules. Use
  orders / order_lines only for cancelled or returned orders, or all orders.
- Periods: use the dates listed under "Dates" for words like hôm qua, tuần này, tháng này;
  "tháng M/Y" is the whole month; ranges include both ends.
- Look up names (products, customers, groups) in the data before filtering on them; the
  question may misspell them or drop accents. Compare with the exact stored value.
- Quantities in base units: qty_base. Money is whole VND.
- The result of your answer SQL must have the shape of the answer: one cell for number,
  percent (a number of percent, 12.5 means 12.5 %), date, boolean or string; one column
  (or one row) for list; columns and rows for table.
- Check intermediate results with a query before answering. Answer only when the
  question's every condition is in your SQL."""

_TYPES_NOTE = """\
Answer types: number (money, counts), percent, date (YYYY-MM-DD, or YYYY-MM for a month),
boolean, string (a name as stored), list (ordered), table."""


@dataclass
class AgentContext:
    connection: duckdb.DuckDBPyConnection
    rules: RuleConfig
    calendar: LunarCalendar
    rule_rows: list[RuleRow]
    readme: str | None = None
    raw_tables: list[Any] = field(default_factory=list)
    # Shop brief (agent/brief.py), made once per shop; "" when off.
    brief: str = ""
    # Checked metric views from rulebook rows (agent/views.py), made once per shop.
    views: list[Any] = field(default_factory=list)


@dataclass
class AgentRun:
    answer: Answer
    sql: str | None = None
    rule: str | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    stop: str | None = None


def _rule_block(question: str, rows: list[RuleRow]) -> str:
    related = related_rows(question, rows, limit=6)
    index = "; ".join(row.name for row in rows)
    parts = ["Rulebook rows that may apply:"]
    parts.extend(f"- {rule_text(row)}" for row in related) if related else parts.append("- (none)")
    parts.append("All rulebook row names (read one with action \"rule\"): " + index)
    return "\n".join(parts)


def build_messages(
    question: str,
    as_of: datetime.date,
    ctx: AgentContext,
    db: AgentDB,
    variant: int,
    readme_chars: int = 1500,
) -> list[dict[str, str]]:
    schema = "Database:\n" + db.describe()
    dates = "Dates:\n" + "\n".join(date_lines(as_of, ctx.rules, ctx.calendar))
    rules = _rule_block(question, ctx.rule_rows)
    readme = ""
    if ctx.readme:
        text = ctx.readme.strip()
        readme = "Shop README:\n" + (text if len(text) <= readme_chars else text[:readme_chars] + "…")
    brief = ("Shop brief:\n" + ctx.brief) if ctx.brief else ""
    views = views_block(ctx.views)
    if variant == 0:
        blocks = [schema, views, brief, dates, rules, readme]
    elif variant == 1:
        blocks = [rules, views, readme, dates, brief, schema]
    else:
        blocks = [schema, rules, views, brief, dates, readme]
    system = "\n\n".join([_INSTRUCTIONS, _TYPES_NOTE, *[b for b in blocks if b]])
    user = f"Question: {question}\nToday (as_of_date): {as_of.isoformat()}"
    user += STRATEGY_HINTS.get(variant, "")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# How each strategy works (variant 0 has no hint). Different ways of working make the
# runs fail differently, so agreement between them means more than two runs of one way.
STRATEGY_HINTS: dict[int, str] = {
    1: "\nFirst decide which rulebook row defines what is asked.",
    2: (
        "\nWork by parts: first list in \"thought\" every condition the question sets "
        "(what is measured, period, filters, grouping, ranking, unit). Check each part with "
        "its own small query (the filter values as stored, the period's rows), then write "
        "the answer SQL so that it holds every listed part."
    ),
}


def _round_half_up(value: Any, places: int) -> Decimal:
    quantum = Decimal(1).scaleb(-places)
    return Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP)


def _scalar(result: SqlResult) -> Any:
    if len(result.rows) != 1 or len(result.columns) != 1:
        raise ValueError(
            f"expected one cell, got {len(result.rows)} rows × {len(result.columns)} columns"
        )
    value = result.rows[0][0]
    if value is None:
        raise ValueError("the result is NULL")
    return value


def to_answer(answer_type: str, result: SqlResult, rules: RuleConfig) -> Answer:
    """The SQL result as an Answer of `answer_type`, or ValueError when its shape differs."""
    if answer_type in {"number", "percent"}:
        value = _scalar(result)
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise ValueError(f"expected a number, got {value!r}")
        if answer_type == "percent":
            return Answer(type="percent", answer=float(_round_half_up(value, rules.percent_decimals)))
        return Answer(type="number", answer=int(_round_half_up(value, 0)))
    if answer_type == "date":
        value = _scalar(result)
        if isinstance(value, datetime.datetime):
            value = value.date()
        if isinstance(value, datetime.date):
            return Answer(type="date", answer=value.isoformat())
        text = str(value).strip()
        try:
            return Answer(type="date", answer=datetime.date.fromisoformat(text[:10]).isoformat())
        except ValueError:
            if len(text) == 7 and text[4] == "-" and text[:4].isdigit() and text[5:].isdigit():
                return Answer(type="date", answer=text)
            raise ValueError(f"expected a date, got {value!r}") from None
    if answer_type == "boolean":
        value = _scalar(result)
        if not isinstance(value, bool):
            raise ValueError(f"expected true/false, got {value!r}")
        return Answer(type="boolean", answer=value)
    if answer_type == "string":
        value = _scalar(result)
        return Answer(type="string", answer=str(plain_value(value)))
    if answer_type == "list":
        if not result.rows:
            raise ValueError("the result has no rows")
        if len(result.rows) == 1 and len(result.columns) > 1:
            cells = list(result.rows[0])
        elif len(result.columns) == 1:
            cells = [row[0] for row in result.rows]
        else:
            raise ValueError("a list is one column or one row")
        if any(cell is None for cell in cells):
            raise ValueError("the list has NULL cells")
        return Answer(type="list", answer=[_list_cell(cell) for cell in cells])
    if answer_type == "table":
        if not result.rows:
            raise ValueError("the result has no rows")
        rows = [[_list_cell(cell) for cell in row] for row in result.rows]
        return Answer(type="table", answer={"columns": list(result.columns), "rows": rows})
    raise ValueError(f"unknown answer type {answer_type!r}")


def _list_cell(cell: Any) -> Any:
    value = plain_value(cell)
    if isinstance(value, float):
        return round(value, 2)
    return value


def _estimate_tokens(messages: list[dict[str, str]]) -> int:
    return sum(len(m["content"]) for m in messages) * 2 // 5 + 8 * len(messages)


def run_agent(
    question: str,
    as_of: datetime.date,
    ctx: AgentContext,
    client: Any,
    variant: int,
    *,
    max_steps: int = 8,
    max_tokens: int = 700,
    budget_tokens: int = 13000,
    sql_timeout_s: float = 10.0,
) -> AgentRun:
    db = AgentDB(ctx.connection, ctx.rules, ctx.raw_tables, timeout_s=sql_timeout_s)
    try:
        if ctx.views:
            db.add_views(ctx.views)
        messages = build_messages(question, as_of, ctx, db, variant)
        steps: list[dict[str, Any]] = []
        failed: dict[str, str] = {}
        for _ in range(max_steps):
            if _estimate_tokens(messages) > budget_tokens:
                return AgentRun(Answer.abstain(), steps=steps, stop="context_budget")
            out = client.chat_json(
                messages, ACTION_SCHEMA, "agent_step", max_tokens=max_tokens,
                required_keys=["action"],
            )
            action = str(out.get("action") or "")
            step: dict[str, Any] = {k: out.get(k) for k in ("thought", "action", "sql", "rule", "answer_type", "reason")}
            steps.append(step)
            messages.append({"role": "assistant", "content": json.dumps(out, ensure_ascii=False)})
            if action == "sql":
                sql_key = " ".join(str(out.get("sql") or "").split()).casefold()
                if sql_key in failed:
                    # Small models resend a failed call unchanged; say so instead of
                    # running it again.
                    feedback = (
                        "You already ran this exact query and it failed: "
                        f"{failed[sql_key][:200]}\nWrite a different query."
                    )
                else:
                    feedback = _run_feedback(db, str(out.get("sql") or ""))
                    if "does not exist" in feedback:
                        feedback += "\nTables and views: " + ", ".join(db.names())
                    if not feedback.startswith("Result:"):
                        failed[sql_key] = feedback
            elif action == "rule":
                row = find_rule(str(out.get("rule") or ""), ctx.rule_rows)
                feedback = rule_text(row) if row else "No rulebook row has that name."
            elif action == "answer":
                answer, feedback = _final(db, out, ctx)
                if answer is not None:
                    step["result"] = answer.model_dump(mode="json")
                    return AgentRun(answer, sql=str(out.get("sql")), rule=str(out.get("rule")), steps=steps, stop="answer")
            elif action == "unanswerable":
                reason = str(out.get("reason") or "") or "the records do not hold it"
                return AgentRun(Answer.unanswerable(reason), steps=steps, stop="unanswerable")
            else:
                return AgentRun(Answer.abstain(), steps=steps, stop="abstain")
            step["feedback"] = feedback[:400]
            messages.append({"role": "user", "content": feedback})
        return AgentRun(Answer.abstain(), steps=steps, stop="max_steps")
    finally:
        db.close()


def _run_feedback(db: AgentDB, sql: str) -> str:
    try:
        return "Result:\n" + render_result(db.run(sql))
    except SqlRejected as exc:
        return f"Rejected: {exc}. Write one read-only SELECT."
    except duckdb.Error as exc:
        return f"SQL error: {str(exc).splitlines()[0][:300]}"


def _final(db: AgentDB, out: dict[str, Any], ctx: AgentContext) -> tuple[Answer | None, str]:
    answer_type = str(out.get("answer_type") or "")
    if answer_type not in ANSWER_TYPES:
        return None, "Give answer_type (number, percent, date, boolean, string, list, table)."
    if cited_rule(str(out.get("rule") or ""), ctx.rule_rows) is None:
        return None, (
            "Put in \"rule\" the exact name of the rulebook row that defines what the "
            "question asks (one of the listed row names)."
        )
    sql = str(out.get("sql") or "")
    if _RAW.search(sql):
        # Raw cells are text ("55.000đ", "25k", Excel serial dates): a CAST on them is
        # silently wrong. Raw sheets are for looking around; answers use the tables.
        return None, (
            "Answer from the database tables, not raw_N sheets (raw cells are unparsed text)."
        )
    if not _reads_a_table(sql):
        return None, (
            "The answer SQL must compute the answer from the tables in one query "
            "(WITH / subqueries), not restate values."
        )
    try:
        result = db.run(sql)
    except SqlRejected as exc:
        return None, f"Rejected: {exc}."
    except duckdb.Error as exc:
        return None, f"SQL error: {str(exc).splitlines()[0][:300]}"
    try:
        return to_answer(answer_type, result, ctx.rules), ""
    except ValueError as exc:
        return None, f"The answer SQL result does not fit {answer_type}: {exc}.\n" + render_result(result, 5)


_FROM = re.compile(r"\bfrom\s+[a-z_\"(]", re.IGNORECASE)


_RAW = re.compile(r"\braw_\d+\b", re.IGNORECASE)


def _reads_a_table(sql: str) -> bool:
    """The query reads at least one table or view (not only literals)."""
    return bool(_FROM.search(_STRING.sub("''", sql)))


def same_answer(a: Answer, b: Answer) -> bool:
    """Two runs agree: same type and the same value (strings compared as the scorer does)."""
    if a.type != b.type:
        return False
    if a.type == "unanswerable":
        return True
    return _norm(a.answer) == _norm(b.answer)


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        return normalise_string(value)
    if isinstance(value, list):
        return [_norm(v) for v in value]
    if isinstance(value, dict):
        return {"rows": _norm(value.get("rows", []))}
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _usable(answer: Answer, allow_unanswerable: bool) -> bool:
    """An answer the gate may accept: not abstain, not a bare zero or empty list, and
    "unanswerable" only when allowed (the agent concludes it too easily from a bad lookup)."""
    if answer.type == "abstain":
        return False
    if answer.type == "unanswerable":
        return allow_unanswerable
    if answer.type in {"number", "percent"} and answer.answer == 0:
        return False
    if answer.type in {"list", "table"} and not answer.answer:
        return False
    return True


def _result_text(answer: Answer) -> str:
    return json.dumps(answer.answer, ensure_ascii=False)


def answer_with_agent(
    question: str,
    as_of: datetime.date,
    ctx: AgentContext,
    client: Any,
    *,
    judge_threshold: float | None = 0.9,
    allow_unanswerable: bool = False,
    strategies: tuple[int, ...] | list[int] = (0, 1),
    min_votes: int = 2,
    **kwargs: Any,
) -> tuple[Answer, dict[str, Any]]:
    """Runs with different strategies (`strategies`, in order) until `min_votes` of them
    give the same usable answer, and a yes/no judge must accept the SQL of each run in
    that group against its cited rule row; else abstain. Runs stop as soon as an answer
    has its votes or no answer can still reach them (with the default two strategies:
    the second run only when the first is usable, and both must agree)."""
    from datamate.agent.judge import judge_probability

    runs: list[AgentRun] = []
    groups: list[list[int]] = []  # indexes of runs with the same usable answer
    winner: list[int] | None = None
    for k, variant in enumerate(strategies):
        left = len(strategies) - k
        best = max((len(g) for g in groups), default=0)
        if best + left < min_votes:
            break
        run = run_agent(question, as_of, ctx, client, variant, **kwargs)
        runs.append(run)
        if not _usable(run.answer, allow_unanswerable):
            continue
        for group in groups:
            if same_answer(runs[group[0]].answer, run.answer):
                group.append(len(runs) - 1)
                break
        else:
            groups.append([len(runs) - 1])
        winner = next((g for g in groups if len(g) >= min_votes), None)
        if winner is not None:
            break
    trace: dict[str, Any] = {
        "runs": [
            {"strategy": v, "stop": r.stop, "answer": r.answer.model_dump(mode="json"), "sql": r.sql, "rule": r.rule, "steps": r.steps}
            for v, r in zip(strategies, runs)
        ],
        "votes": [len(g) for g in groups],
    }
    trace["agreed"] = winner is not None
    if winner is None:
        return Answer.abstain(), trace
    first = runs[winner[0]].answer
    if judge_threshold is not None and first.type != "unanswerable":
        probs = []
        for index in winner:
            run = runs[index]
            row = cited_rule(run.rule or "", ctx.rule_rows)
            rule = f"{row.name}: {row.text}" if row else (run.rule or "")
            note = view_sql_note(run.sql or "", ctx.views)
            if note:
                rule += "\n" + note
            probs.append(
                judge_probability(question, as_of, rule, run.sql or "", _result_text(run.answer), client)
            )
        trace["judge_p"] = [round(p, 4) for p in probs]
        if min(probs) < judge_threshold:
            return Answer.abstain(), trace
    return first, trace
