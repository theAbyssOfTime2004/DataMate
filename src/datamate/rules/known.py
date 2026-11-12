"""Rule rows the fixed pipeline was built for (the train rulebook), and which rows of a
split's rulebook are new to it.

A question about a new row is not left to the fixed pipeline: its families compute the
terms they were built for, and a new definition read as the closest old one gives a wrong
answer (−1) where abstaining gives 0 (settings.new_term_gate).
"""

from __future__ import annotations

import json
from functools import lru_cache

from datamate.config import PROJECT_ROOT
from datamate.query.grounding import fold
from datamate.rules.parse_rulebook import RuleRow

KNOWN_ROWS_PATH = PROJECT_ROOT / "rules" / "known_rows.json"
# The same name with this little overlap of definition words is another definition.
SAME_DEFINITION = 0.6


@lru_cache(maxsize=1)
def known_rows() -> dict[str, list[frozenset[str]]]:
    """Folded name -> the word sets of its known definitions ({} when the file is missing)."""
    if not KNOWN_ROWS_PATH.is_file():
        return {}
    out: dict[str, list[frozenset[str]]] = {}
    for item in json.loads(KNOWN_ROWS_PATH.read_text(encoding="utf-8")):
        out.setdefault(item["name"], []).append(frozenset(item["words"]))
    return out


def _overlap(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def is_new_row(row: RuleRow, known: dict[str, list[frozenset[str]]] | None = None) -> bool:
    known = known_rows() if known is None else known
    if not known:
        return False  # nothing to compare with: never gate
    defs = known.get(fold(row.name))
    if not defs:
        return True
    words = frozenset(fold(row.text).split())
    return max(_overlap(words, d) for d in defs) < SAME_DEFINITION


def new_rows(rows: list[RuleRow], known: dict[str, list[frozenset[str]]] | None = None) -> list[RuleRow]:
    return [row for row in rows if is_new_row(row, known)]
