"""Metric views for the fallback agent: the rulebook as a semantic layer over the shop.

Once per shop, before the agent answers anything there:
1. the model picks the rulebook rows that define a measure this shop's records can
   compute (nights stayed, debt collected, prescriptions filled …);
2. for each, the model writes ONE view: a SELECT with one row per record the rule
   counts or sums, an `event_date` that places the record in a period and a `value`
   that the rule adds up (1 when it counts), plus the keys questions filter or group by;
3. code runs each view on the shop's data and keeps it only when it reads the database
   tables (not raw sheets), returns rows, and its dates and values are filled in.
Every agent run of the shop then sees the same checked views (m_<rule name>) and answers
"how much X in period P by G" as an aggregate over the view instead of re-deriving the
rule's SQL each time. The judge sees the view's SQL with the answer.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import duckdb

from datamate.agent.tools import AgentDB, SqlRejected, check_sql, plain_value, rule_text
from datamate.llm.client import LLMUnavailable
from datamate.query.grounding import fold
from datamate.rules.parse_rulebook import RuleRow

logger = logging.getLogger(__name__)

MAX_VIEWS = 8
_RAW = re.compile(r"\braw_\d+\b", re.IGNORECASE)


@dataclass(frozen=True)
class MetricView:
    name: str  # m_<folded rule name>
    rule: str  # the rule row's name
    sql: str
    columns: tuple[str, ...]
    rows: int
    first_date: str
    last_date: str

    def describe(self) -> str:
        return (
            f"{self.name} (rule \"{self.rule}\"): {self.rows} rows, event_date "
            f"{self.first_date}..{self.last_date}; columns: {', '.join(self.columns)}"
        )


_PICK_SYSTEM = """\
You prepare one Vietnamese shop's records for questions. Below are the shop's database,
README and rulebook rows. Pick the rulebook rows that define a MEASURE this shop's records
can compute: something counted or summed over records (nights stayed, visits, debt
collected, quantity in a unit, revenue of a kind …), as the row defines it. Leave out rows
about other kinds of shops, rows the records cannot compute, and rows that only state
general conventions (rounding, week start, date formats). Pick at most 8, most useful first;
pick none when none fits."""

_DEFINE_SYSTEM = """\
You turn one rulebook definition into a DuckDB view over one shop's database (below).
Write ONE read-only SELECT that returns one row per record the definition counts or sums,
with these columns:
- event_date (DATE): the date that places the record in a period, as the rule says
  (ordered, paid, checked out …);
- value (a number): what the rule adds up for that record; 1 when the rule counts records;
- the keys questions filter or group by, when the records hold them: order_id,
  product_name, category, customer_name, employee_id, and the shop's own attribute
  columns the rule mentions.
Apply every condition of the rule (statuses, exclusions, kinds of records). Read only the
database tables and views (sales_lines, sales_orders, orders, order_lines, …), never the
raw_N sheets; join order_attributes / order_measures for the shop's extra columns. When the
records cannot compute the definition, put "" in sql."""


def _messages(system: str, db: AgentDB, readme: str | None, extra: str) -> list[dict[str, str]]:
    blocks = ["Database:\n" + db.describe()]
    if readme and readme.strip():
        text = readme.strip()
        blocks.append("Shop README:\n" + (text if len(text) <= 3000 else text[:3000] + "…"))
    blocks.append(extra)
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(blocks)}]


def view_name(rule_name: str, taken: set[str]) -> str:
    base = "m_" + "_".join(fold(rule_name).split())[:36].rstrip("_")
    name, k = base, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    return name


def check_view(db: AgentDB, name: str, rule: str, sql: str) -> MetricView | str:
    """The view when it runs and holds what a metric view needs, else why not."""
    if not sql.strip():
        return "no SQL"
    if _RAW.search(sql):
        return "the view reads raw_N sheets; read the database tables"
    try:
        sql = check_sql(sql)  # one SELECT, without comments or a trailing ";"
        cols = db.run(f"SELECT * FROM ({sql}) LIMIT 0").columns
        lowered = [c.lower() for c in cols]
        if "event_date" not in lowered or "value" not in lowered:
            return f"the view needs columns event_date and value; it has {', '.join(cols)}"
        stats = db.run(
            "SELECT COUNT(*), COUNT(value), COUNT(TRY_CAST(event_date AS DATE)), "
            "MIN(TRY_CAST(event_date AS DATE)), MAX(TRY_CAST(event_date AS DATE)), "
            f"COUNT(TRY_CAST(value AS DOUBLE)) FROM ({sql})"
        ).rows[0]
    except SqlRejected as exc:
        return f"rejected: {exc}"
    except duckdb.Error as exc:
        return f"SQL error: {str(exc).splitlines()[0][:300]}"
    n, n_value, n_date, first, last, n_number = stats
    if not n:
        return "the view returns no rows"
    if n_date < 0.95 * n:
        return f"event_date is empty or not a date in {n - n_date} of {n} rows"
    if n_value < 0.95 * n or n_number < n_value:
        return f"value is empty or not a number in {n - min(n_value, n_number)} of {n} rows"
    return MetricView(
        name=name,
        rule=rule,
        sql=sql,
        columns=tuple(cols),
        rows=int(n),
        first_date=str(plain_value(first)),
        last_date=str(plain_value(last)),
    )


def build_views(
    connection: duckdb.DuckDBPyConnection,
    rules: Any,
    raw_tables: list[Any],
    readme: str | None,
    rule_rows: list[RuleRow],
    client: Any,
    max_tokens: int = 1500,
) -> list[MetricView]:
    """Checked metric views for the shop (an empty list when none came out)."""
    if not rule_rows:
        return []
    db = AgentDB(connection, rules, raw_tables)
    views: list[MetricView] = []
    try:
        names = list(dict.fromkeys(row.name for row in rule_rows))
        listing = "Rulebook rows:\n" + "\n".join(f"- {rule_text(row)}" for row in rule_rows)
        pick_schema = {
            "type": "object",
            "properties": {
                "rows": {"type": "array", "items": {"type": "string", "enum": names}, "maxItems": MAX_VIEWS}
            },
            "required": ["rows"],
            "additionalProperties": False,
        }
        try:
            picked = client.chat_json(
                _messages(_PICK_SYSTEM, db, readme, listing), pick_schema, "metric_rows",
                max_tokens=max_tokens, required_keys=["rows"],
            ).get("rows") or []
        except LLMUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 — no views, the agent works as before
            logger.warning("metric view pick failed: %s", exc)
            return []
        by_name = {row.name: row for row in rule_rows}
        taken: set[str] = set()
        define_schema = {
            "type": "object",
            "properties": {"sql": {"type": "string"}, "note": {"type": "string"}},
            "required": ["sql", "note"],
            "additionalProperties": False,
        }
        for rule_name in dict.fromkeys(str(n) for n in picked):
            row = by_name.get(rule_name)
            if row is None or len(views) >= MAX_VIEWS:
                continue
            name = view_name(row.name, taken)
            messages = _messages(_DEFINE_SYSTEM, db, readme, f"Rule: {rule_text(row)}\nWrite the view.")
            for _attempt in range(2):
                try:
                    out = client.chat_json(
                        messages, define_schema, "metric_view", max_tokens=max_tokens,
                        required_keys=["sql"],
                    )
                except LLMUnavailable:
                    raise
                except Exception as exc:  # noqa: BLE001 — skip this row
                    logger.warning("metric view for %r failed: %s", row.name, exc)
                    break
                sql = str(out.get("sql") or "")
                if not sql.strip():
                    break  # the model says the records cannot compute it
                checked = check_view(db, name, row.name, sql)
                if isinstance(checked, MetricView):
                    views.append(checked)
                    taken.add(name)
                    db.add_views([checked])  # later views may build on earlier ones
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": sql},
                    {"role": "user", "content": f"The view does not work: {checked}. Write it again."},
                ]
    finally:
        db.close()
    return views


def views_block(views: list[MetricView]) -> str:
    if not views:
        return ""
    lines = [
        "Metric views (made from rulebook rows and checked on this shop's data; one row per "
        "record, event_date places it in a period, value is what the rule adds up). When the "
        "question asks for one of these terms, filter the view's event_date to the period and "
        "aggregate value (SUM, or COUNT(*) for records), grouping or filtering by its keys; "
        "cite the view's rule row:"
    ]
    lines.extend(f"- {v.describe()}" for v in views)
    return "\n".join(lines)


def view_sql_note(sql: str, views: list[MetricView]) -> str:
    """The definitions of the views an answer SQL reads (for the judge)."""
    used = [v for v in views if re.search(rf"\b{re.escape(v.name)}\b", sql, re.IGNORECASE)]
    return "\n".join(f"View {v.name} = {v.sql}" for v in used)
