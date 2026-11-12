"""Shop brief for the fallback agent: read the shop once, write down what it means.

Made once per shop (not per question) before the agent answers anything there:
- data facts computed by code: rows per table, the date range of each date column, the
  kinds of each short text column (statuses, payment methods, attribute names …);
- notes the model writes after reading the database description, the README and the
  rulebook: what the shop records, what its unusual columns and values mean, and which
  table / column each shop-specific rule row needs.
Every question's agent runs then start from the same reading of the shop instead of
rediscovering it (and each time a little differently).
"""

from __future__ import annotations

import logging
from typing import Any

import duckdb

from datamate.agent.tools import AgentDB, plain_value, rule_text
from datamate.llm.client import LLMUnavailable
from datamate.rules.parse_rulebook import RuleRow

logger = logging.getLogger(__name__)

_MAX_KINDS = 12
_FACTS_CHARS = 2500

BRIEF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "notes": {"type": "array", "items": {"type": "string"}, "maxItems": 14},
    },
    "required": ["notes"],
    "additionalProperties": False,
}

_BRIEF_SYSTEM = """\
You are a data analyst preparing notes on one Vietnamese shop's records before anyone asks
questions about them. The records are in a DuckDB database (described below), with the
shop's README and the rulebook that defines its business terms.

Write at most 12 short notes (one or two sentences each), only what the description,
data facts, README or rulebook show; never guess. Cover, when they apply:
- what the shop sells and what one order / line / unit is;
- columns or values whose meaning is not obvious (codes, abbreviations, statuses,
  attribute names), and the stored values to filter on;
- for each rulebook row that is specific to this shop, the table and columns that hold
  what it needs (or that nothing in the records holds it);
- traps: two columns that look alike, money or quantity in unusual units, dates that
  mean different events (ordered / delivered / checked in …).
Write the notes in English; keep stored values exactly as they appear."""


def data_facts(db: AgentDB) -> str:
    """Row counts, date ranges and short value lists of the canonical tables."""
    lines: list[str] = []
    for table in db.tables:
        try:
            columns = db._columns(table)  # noqa: SLF001 — same module family
            count = db.cur.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        except duckdb.Error:
            continue
        parts = [f"{table}: {count} rows"]
        for column, kind in columns:
            if column in {"src_file", "src_sheet", "src_row"}:
                continue
            kind = kind.lower()
            try:
                if kind in {"date", "timestamp"} or kind.startswith("timestamp"):
                    lo, hi = db.cur.execute(
                        f'SELECT MIN("{column}"), MAX("{column}") FROM "{table}"'
                    ).fetchone()
                    if lo is not None:
                        parts.append(f"{column} {plain_value(lo)}..{plain_value(hi)}")
                elif kind == "varchar":
                    rows = db.cur.execute(
                        f'SELECT "{column}", COUNT(*) FROM "{table}" WHERE "{column}" IS NOT NULL '
                        f"GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT {_MAX_KINDS + 1}"
                    ).fetchall()
                    if 0 < len(rows) <= _MAX_KINDS:
                        kinds = ", ".join(f"{_short(v)} ({n})" for v, n in rows)
                        parts.append(f"{column}: {kinds}")
            except duckdb.Error:
                continue
        lines.append("; ".join(parts))
    if "order_attributes" in db.tables:
        try:
            rows = db.cur.execute(
                "SELECT name, COUNT(DISTINCT value), COUNT(*) FROM order_attributes "
                "GROUP BY 1 ORDER BY 3 DESC LIMIT 20"
            ).fetchall()
            for name, kinds, n in rows:
                lines.append(f"order_attributes name={_short(name)}: {n} rows, {kinds} distinct values")
        except duckdb.Error:
            pass
    text = "\n".join(lines)
    return text if len(text) <= _FACTS_CHARS else text[: _FACTS_CHARS - 1] + "…"


def _short(value: Any) -> str:
    text = str(plain_value(value))
    return text if len(text) <= 30 else text[:29] + "…"


def brief_messages(
    db: AgentDB,
    readme: str | None,
    rule_rows: list[RuleRow],
    facts: str,
    readme_chars: int = 4000,
    rules_chars: int = 3500,
) -> list[dict[str, str]]:
    blocks = ["Database:\n" + db.describe(), "Data facts:\n" + facts]
    if readme and readme.strip():
        text = readme.strip()
        blocks.append("Shop README:\n" + (text if len(text) <= readme_chars else text[:readme_chars] + "…"))
    if rule_rows:
        rules = "\n".join(f"- {rule_text(row)}" for row in rule_rows)
        blocks.append("Rulebook:\n" + (rules if len(rules) <= rules_chars else rules[:rules_chars] + "…"))
    return [
        {"role": "system", "content": _BRIEF_SYSTEM},
        {"role": "user", "content": "\n\n".join(blocks) + "\n\nWrite the notes."},
    ]


def make_brief(
    connection: duckdb.DuckDBPyConnection,
    rules: Any,
    raw_tables: list[Any],
    readme: str | None,
    rule_rows: list[RuleRow],
    client: Any,
    max_tokens: int = 1200,
) -> str:
    """Data facts plus the model's notes, as one text block ("" when nothing came out)."""
    db = AgentDB(connection, rules, raw_tables)
    try:
        facts = data_facts(db)
        notes: list[str] = []
        try:
            out = client.chat_json(
                brief_messages(db, readme, rule_rows, facts), BRIEF_SCHEMA, "shop_brief",
                max_tokens=max_tokens, required_keys=["notes"],
            )
            notes = [str(n).strip() for n in (out.get("notes") or []) if str(n).strip()][:12]
        except LLMUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 — the facts alone still help
            logger.warning("shop brief notes failed: %s", exc)
    finally:
        db.close()
    parts = []
    if facts:
        parts.append("Data facts:\n" + facts)
    if notes:
        parts.append("Analyst notes (check a note with a query before relying on it):\n"
                     + "\n".join(f"- {n}" for n in notes))
    return "\n\n".join(parts)
