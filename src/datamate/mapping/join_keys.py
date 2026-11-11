"""Repair the order / order-line join key from the data itself.

The mapping model picks which raw column holds the order id in the orders table and in the
order-lines table. When the two do not match (validate: "Join key mismatch"), a shop loses
every question. The re-ask goes to one model step and often keeps the same wrong column,
so before (and after) re-asking, the key is searched in the data: the column pair whose
values match each other the way the validator requires.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Same bar as validate_mapping: at most this share of orders without lines and of line
# order ids without an order.
MAX_UNMATCHED_SHARE = 0.05
# An orders-table column is a candidate id when most of its values are distinct.
MIN_ORDER_ID_DISTINCT = 0.9
_META_COLUMNS = frozenset({"__file", "__sheet", "__row"})


@dataclass(frozen=True)
class JoinFix:
    orders_column: str
    lines_column: str
    orders_without_lines: float
    orphan_line_orders: float


def _values(df: Any, column: str) -> set[str]:
    """Order ids as the ETL reads them: text cells, stripped, empty cells skipped."""
    out: set[str] = set()
    for value in df[column].tolist():
        if isinstance(value, str):
            text = value.strip()
            if text:
                out.add(text)
    return out


def _id_like(df: Any, column: str) -> bool:
    cells = [v.strip() for v in df[column].tolist() if isinstance(v, str) and v.strip()]
    return bool(cells) and len(set(cells)) >= MIN_ORDER_ID_DISTINCT * len(cells)


def _shares(order_ids: set[str], line_ids: set[str]) -> tuple[float, float]:
    if not order_ids or not line_ids:
        return 1.0, 1.0
    shared = len(order_ids & line_ids)
    n_orders = len(order_ids)
    return (n_orders - shared) / n_orders, (len(line_ids) - shared) / n_orders


def join_ok(orders_df: Any, orders_col: str, lines_df: Any, lines_col: str) -> bool:
    """The validator's test on raw values (both shares at most MAX_UNMATCHED_SHARE)."""
    if orders_col not in orders_df.columns or lines_col not in lines_df.columns:
        return False
    without, orphan = _shares(_values(orders_df, orders_col), _values(lines_df, lines_col))
    return without <= MAX_UNMATCHED_SHARE and orphan <= MAX_UNMATCHED_SHARE


def find_join_fix(
    orders_df: Any,
    lines_df: Any,
    orders_col: str | None,
    lines_col: str | None,
) -> JoinFix | None:
    """The column pair that joins orders to lines, changing as little as possible.

    Tries, in order: keep the orders column and find the lines column; keep the lines
    column and find the orders column; then any pair. Within a stage the pair with the
    fewest unmatched ids wins; a tie between different pairs returns None (ambiguous).
    """
    order_cols = [c for c in orders_df.columns if c not in _META_COLUMNS]
    line_cols = [c for c in lines_df.columns if c not in _META_COLUMNS]
    order_values = {c: _values(orders_df, c) for c in order_cols if _id_like(orders_df, c)}
    line_values = {c: _values(lines_df, c) for c in line_cols}

    stages: list[list[tuple[str, str]]] = []
    if orders_col in order_values:
        stages.append([(orders_col, lc) for lc in line_values])
    if lines_col in line_values:
        stages.append([(oc, lines_col) for oc in order_values])
    stages.append([(oc, lc) for oc in order_values for lc in line_values])

    for pairs in stages:
        scored: list[tuple[float, str, str, float, float]] = []
        for oc, lc in pairs:
            without, orphan = _shares(order_values[oc], line_values[lc])
            if without <= MAX_UNMATCHED_SHARE and orphan <= MAX_UNMATCHED_SHARE:
                scored.append((without + orphan, oc, lc, without, orphan))
        if not scored:
            continue
        scored.sort()
        best = scored[0]
        for other in scored[1:]:
            if other[0] != best[0]:
                break
            # Two columns holding the same ids (an id copied to a second column) are not
            # a real choice; different ids matching equally well are.
            if order_values[other[1]] != order_values[best[1]] or (
                line_values[other[2]] != line_values[best[2]]
            ):
                return None
        return JoinFix(best[1], best[2], best[3], best[4])
    return None
