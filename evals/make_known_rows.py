r"""Write rules/known_rows.json: the rule rows of the train rulebook, folded.

These are the rows the fixed pipeline was built and checked against. At run time a rule
row of the split's rulebook that is not among them (or has the same name with another
definition) is "new": a question about it is not left to the fixed pipeline
(settings.new_term_gate). The file holds folded names and words only, for comparison;
it never goes into a prompt.

Usage:
    .venv\Scripts\python evals/make_known_rows.py            (train rulebook under DATA_ROOT)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from datamate.config import settings
from datamate.query.grounding import fold
from datamate.rules.parse_rulebook import parse_rulebook


def main() -> int:
    rows = parse_rulebook(settings.split_dir("train") / "rulebook.md")
    out = [{"name": fold(r.name), "words": sorted(set(fold(r.text).split()))} for r in rows]
    path = PROJECT_ROOT / "rules" / "known_rows.json"
    lines = ",\n".join(json.dumps(x, ensure_ascii=False) for x in out)
    path.write_text("[\n" + lines + "\n]\n", encoding="utf-8")
    print(f"{len(out)} rows -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
