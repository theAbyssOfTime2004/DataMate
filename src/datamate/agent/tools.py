"""Read-only tools for the fallback agent: the shop's DuckDB as views, dates, rule rows.

Every agent run gets its own DuckDB cursor (a separate connection to the same read-only
database), so temp views and an interrupted query never touch the engine's connection.
"""

from __future__ import annotations

import datetime
import re
import threading
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import duckdb

from datamate.query.grounding import fold
from datamate.rules.model import RuleConfig
from datamate.rules.parse_rulebook import RuleRow
from datamate.timeres import LunarCalendar
from datamate.timeres.periods import (
    LastNDaysExpr,
    MonthLastExpr,
    MonthThisExpr,
    QuarterExpr,
    TetExpr,
    TodayExpr,
    WeekLastExpr,
    WeekThisExpr,
    YearExpr,
    YesterdayExpr,
    YtdExpr,
    resolve,
    resolve_compare,
)

# Statements other than one SELECT (or WITH … SELECT), and functions that read files.
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|create|drop|alter|attach|detach|copy|export|import|pragma|"
    r"install|load|set|reset|call|checkpoint|vacuum|begin|commit|rollback|grant|"
    r"read_csv\w*|read_parquet|read_json\w*|read_text|read_blob|glob|parquet_scan|"
    r"sniff_csv|getenv)\b",
    re.IGNORECASE,
)
_COMMENT = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)
_STRING = re.compile(r"'(?:[^']|'')*'")
# Quoted identifiers ("Ngày đặt", "Ghi chú set"): names, never keywords.
_QUOTED = re.compile(r'"(?:[^"]|"")*"')
_MAX_CELL = 60


class SqlRejected(ValueError):
    """The statement is not one read-only SELECT."""


def check_sql(sql: str) -> str:
    """The statement without comments and a trailing semicolon, or SqlRejected."""
    text = _COMMENT.sub(" ", sql).strip().rstrip(";").strip()
    if not text:
        raise SqlRejected("empty statement")
    bare = _QUOTED.sub('""', _STRING.sub("''", text))
    if ";" in bare:
        raise SqlRejected("one statement only")
    if not re.match(r"(?is)^\s*(select|with)\b", bare):
        raise SqlRejected("only SELECT or WITH … SELECT")
    found = _FORBIDDEN.search(bare)
    if found:
        raise SqlRejected(f"not allowed: {found[0]}")
    return text


@dataclass
class SqlResult:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    total: int


def plain_value(value: Any) -> Any:
    """A JSON-ready cell: Decimal as int/float, dates as ISO text."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, datetime.datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def render_result(result: SqlResult, limit: int = 20) -> str:
    """Rows as compact text for the model (first `limit` rows)."""
    if not result.rows:
        return f"columns: {', '.join(result.columns)}\n(0 rows)"
    lines = [" | ".join(result.columns)]
    for row in result.rows[:limit]:
        cells = []
        for cell in row:
            text = "NULL" if cell is None else str(plain_value(cell))
            cells.append(text if len(text) <= _MAX_CELL else text[: _MAX_CELL - 1] + "…")
        lines.append(" | ".join(cells))
    more = result.total - min(limit, len(result.rows))
    if more > 0:
        lines.append(f"(… {more} more rows, {result.total} in all)")
    else:
        lines.append(f"({result.total} rows)")
    return "\n".join(lines)


# Canonical tables the agent sees, with a one-line meaning each.
_TABLE_NOTES: dict[str, str] = {
    "orders": "every order with its status (completed / cancelled / returned …)",
    "order_lines": "every line of every order (cancelled and returned orders too)",
    "products": "product catalog",
    "unit_conversions": "1 unit = factor × base_unit, per product",
    "customers": "customers",
    "payments": "payments received",
    "debts": "orders sold on credit and what is still owed",
    "purchases": "purchase receipts from suppliers",
    "purchase_lines": "lines of purchase receipts (lot and expiry when recorded)",
    "suppliers": "suppliers",
    "stock_snapshot": "stock on hand counted on as_of_date",
    "stock_moves": "stock in / out movements",
    "lots": "lots received with expiry dates",
    "sale_lots": "which lot each sold line came from",
    "price_history": "selling price from effective_date on",
    "expenses": "shop expenses (rent, wages, utilities …)",
    "deliveries": "delivery trips of orders",
    "drug_info": "drug details (prescription, active ingredient)",
    "order_attributes": "extra text columns of the sales book, per order (name = column)",
    "order_measures": "extra number columns of the sales book, per order",
    "order_adjustments": "order-level money lines kept out of goods (voucher, points, shipping fee)",
}


class AgentDB:
    """One agent run's view of the shop."""

    def __init__(
        self,
        connection: duckdb.DuckDBPyConnection,
        rules: RuleConfig,
        raw_tables: list[Any] | None = None,
        timeout_s: float = 10.0,
        max_rows: int = 200,
    ) -> None:
        self.cur = connection.cursor()
        self.rules = rules
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self.tables = self._present_tables()
        self._create_views()
        self.raw_names = self._register_raw(raw_tables or [])
        self.view_names: list[str] = []

    def add_views(self, views: list[Any]) -> None:
        """Metric views (agent/views.py) as temp views of this cursor; a view that no
        longer runs is left out."""
        for view in views:
            try:
                self.cur.execute(f'CREATE OR REPLACE TEMP VIEW "{view.name}" AS {view.sql}')
            except duckdb.Error:
                continue
            if view.name not in self.view_names:
                self.view_names.append(view.name)

    def names(self) -> list[str]:
        """Every table and view the agent may read."""
        sales = ["sales_lines", "sales_orders"] if "orders" in self.tables else []
        return [*sales, *self.tables, *self.view_names, *(n for n, _ in self.raw_names)]

    def close(self) -> None:
        try:
            self.cur.close()
        except duckdb.Error:
            pass

    def _present_tables(self) -> list[str]:
        rows = self.cur.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' AND table_type = 'BASE TABLE' ORDER BY table_name"
        ).fetchall()
        present = []
        for (name,) in rows:
            if self.cur.execute(f'SELECT 1 FROM "{name}" LIMIT 1').fetchone() is not None:
                present.append(name)
        return present

    def _revenue_where(self) -> str:
        statuses = [s for s in self.rules.revenue_statuses]
        parts = [
            "o.status IN (" + ", ".join(f"'{s}'" for s in statuses) + ")" if statuses else "FALSE"
        ]
        if self.rules.exclude_orders_with_return:
            parts.append("NOT COALESCE(o.has_return, FALSE)")
        return " AND ".join(parts)

    def _create_views(self) -> None:
        if "orders" not in self.tables:
            return
        where = self._revenue_where()
        self.cur.execute(f"CREATE OR REPLACE TEMP VIEW sales_orders AS SELECT o.* FROM orders o WHERE {where}")
        if "order_lines" in self.tables:
            category = (
                ", p.category"
                if "products" in self.tables and self._has_values("products", "category")
                else ""
            )
            join = (
                " LEFT JOIN products p ON p.product_key = l.product_key" if category else ""
            )
            self.cur.execute(
                "CREATE OR REPLACE TEMP VIEW sales_lines AS SELECT l.*, o.order_date, o.order_ts, "
                "o.customer_key, o.customer_name, o.payment_method, o.channel, o.employee_id"
                f"{category} FROM order_lines l JOIN orders o ON o.order_id = l.order_id"
                f"{join} WHERE {where}"
            )

    def _has_values(self, table: str, column: str) -> bool:
        sql = f'SELECT 1 FROM "{table}" WHERE "{column}" IS NOT NULL LIMIT 1'
        try:
            return self.cur.execute(sql).fetchone() is not None
        except duckdb.Error:
            return False

    def _register_raw(self, raw_tables: list[Any]) -> list[tuple[str, Any]]:
        out = []
        for index, table in enumerate(raw_tables, start=1):
            df = getattr(table, "df", None)
            if df is None or len(df) == 0:
                continue
            name = f"raw_{index}"
            try:
                self.cur.register(name, df)
            except duckdb.Error:
                continue
            out.append((name, table))
        return out

    def run(self, sql: str) -> SqlResult:
        text = check_sql(sql)
        timer = threading.Timer(self.timeout_s, self.cur.interrupt)
        timer.start()
        try:
            self.cur.execute(text)
            columns = [d[0] for d in (self.cur.description or [])]
            rows = self.cur.fetchmany(self.max_rows + 1)
        finally:
            timer.cancel()
        total = len(rows)
        if total > self.max_rows:
            rows = rows[: self.max_rows]
        return SqlResult(columns=columns, rows=[tuple(r) for r in rows], total=total)

    # ---------- description ----------
    def _columns(self, table: str) -> list[tuple[str, str]]:
        return [
            (str(name), str(kind))
            for name, kind in self.cur.execute(
                "SELECT column_name, data_type FROM information_schema.columns "
                "WHERE table_name = ? ORDER BY ordinal_position",
                [table],
            ).fetchall()
        ]

    def _samples(self, table: str, column: str, k: int = 3, all_up_to: int = 10) -> list[str]:
        """A few values; every value when the column holds at most `all_up_to` kinds."""
        try:
            rows = self.cur.execute(
                f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL '
                f"LIMIT {all_up_to + 1}"
            ).fetchall()
        except duckdb.Error:
            return []
        if len(rows) > all_up_to:
            rows = rows[:k]
        out = []
        for (value,) in rows:
            text = str(plain_value(value))
            out.append(text if len(text) <= 40 else text[:39] + "…")
        return out

    def _describe_table(self, table: str, note: str | None) -> str:
        count = self.cur.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        head = f"{table} ({count} rows)" + (f" — {note}" if note else "")
        cols = []
        for column, kind in self._columns(table):
            if column in {"src_file", "src_sheet", "src_row"}:
                continue
            samples = self._samples(table, column)
            if not samples:
                continue  # never recorded in this shop
            cols.append(f"  {column} {kind.lower()}: {'; '.join(samples)}")
        return "\n".join([head, *cols])

    def describe(self) -> str:
        parts = []
        if "orders" in self.tables:
            parts.append(
                self._describe_table(
                    "sales_lines",
                    "lines of orders that count for revenue (rulebook status rules applied); "
                    "line_amount is the line's revenue, qty_base the quantity in base unit",
                )
            )
            parts.append(
                "sales_orders — the rows of orders that count for revenue and order counts "
                "(same columns as orders)"
            )
        for table in self.tables:
            parts.append(self._describe_table(table, _TABLE_NOTES.get(table)))
        for name, table in self.raw_names:
            parts.append(self._describe_raw(name, table))
        return "\n\n".join(parts)

    def _describe_raw(self, name: str, table: Any) -> str:
        sources = getattr(table, "sources", []) or []
        where = ", ".join(
            f"{s.file}" + (f" / {s.sheet}" if getattr(s, "sheet", None) else "") for s in sources[:2]
        )
        head = f'{name} ({len(table.df)} rows) — raw sheet as text cells, from {where}'
        cols = []
        for column in list(table.df.columns)[:30]:
            samples = self._samples(name, str(column), 2)
            if samples:
                cols.append(f'  "{column}": {"; ".join(samples)}')
        return "\n".join([head, *cols])


# ---------- dates ----------
def date_lines(as_of: datetime.date, rules: RuleConfig, calendar: LunarCalendar) -> list[str]:
    """Named periods resolved with the rulebook's own date rules (end clipped to today)."""
    named: list[tuple[str, Any, str | None]] = [
        ("hôm nay", TodayExpr(), None),
        ("hôm qua", YesterdayExpr(), None),
        ("7 ngày gần nhất", LastNDaysExpr(n=7), None),
        ("30 ngày gần nhất", LastNDaysExpr(n=30), None),
        ("tuần này", WeekThisExpr(), None),
        ("tuần trước", WeekLastExpr(), None),
        ("tháng này", MonthThisExpr(), None),
        ("tháng trước", MonthLastExpr(), None),
        ("cùng kỳ tháng trước (so với tháng này)", MonthThisExpr(), "previous_period"),
        ("quý này", QuarterExpr(q=(as_of.month - 1) // 3 + 1, year=as_of.year), None),
        ("từ đầu năm tới nay", YtdExpr(), None),
        ("năm trước", YearExpr(year=as_of.year - 1), None),
        ("Tết năm nay", TetExpr(year=as_of.year), None),
        ("Tết năm trước", TetExpr(year=as_of.year - 1), None),
    ]
    out = [f"today (as_of_date) = {as_of.isoformat()} ({_weekday(as_of)})"]
    for label, expr, compare in named:
        try:
            window = (
                resolve_compare(expr, compare, as_of, rules, calendar)
                if compare
                else resolve(expr, as_of, rules, calendar)
            )
        except Exception:  # noqa: BLE001 — a period the calendar cannot place is left out
            continue
        if window.start == window.end:
            out.append(f"{label}: {window.start.isoformat()}")
        else:
            out.append(f"{label}: {window.start.isoformat()} .. {window.end.isoformat()}")
    return out


_WEEKDAYS = ("thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật")


def _weekday(day: datetime.date) -> str:
    return _WEEKDAYS[day.weekday()]


# ---------- rule rows ----------
def cited_rule(name: str, rows: list[RuleRow]) -> RuleRow | None:
    """The row the answer cites: its exact name (accents and case aside), optionally
    followed by ":" and the row text. No closest-name guess."""
    want = fold(name)
    if not want:
        return None
    for row in rows:
        have = fold(row.name)
        if want == have or (want.startswith(have + " ") and ":" in name):
            return row
    return None


def find_rule(name: str, rows: list[RuleRow]) -> RuleRow | None:
    """The row whose name matches `name` (accents and case aside), else the closest one
    (only for reading a row while exploring)."""
    exact = cited_rule(name, rows)
    if exact is not None:
        return exact
    want = fold(name)
    if not want:
        return None
    words = set(want.split())
    scored = [
        (len(words & set(fold(row.name).split())), -index, row) for index, row in enumerate(rows)
    ]
    scored = [item for item in scored if item[0] > 0]
    if not scored:
        return None
    return max(scored, key=lambda item: (item[0], item[1]))[2]


def rule_text(row: RuleRow) -> str:
    return f"[{row.section_path}] {row.name}: {row.text}"
