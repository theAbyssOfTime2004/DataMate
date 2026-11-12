"""Copy a split directory with only some shops (e.g. the val shops of train) for a
predict run on a rented box. Answers are left out: score the run locally.

Usage:
    .venv\\Scripts\\python evals/make_subsplit.py --src train --subset val --out dist/vast/train_val
    .venv\\Scripts\\python evals/make_subsplit.py --src train --shops biz_104,biz_110 --out ...
    .venv\\Scripts\\python evals/make_subsplit.py --src train --ids set.json --out ...
      (set.json: a list of question ids, or of objects with "id"; their shops are kept)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from datamate.config import settings

_SPLIT_FILES = ("rulebook.md", "calendar.csv")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="split name under DATA_ROOT (train)")
    ap.add_argument("--subset", help="a key of evals/splits.yaml (val, holdout_family, dev, poc)")
    ap.add_argument("--shops", help="comma-separated business ids")
    ap.add_argument("--ids", type=Path, help="JSON list of question ids to keep")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if sum(map(bool, (args.subset, args.shops, args.ids))) != 1:
        ap.error("give exactly one of --subset / --shops / --ids")
    ids: set[str] | None = None
    if args.ids:
        items = json.loads(args.ids.read_text(encoding="utf-8"))
        ids = {x["id"] if isinstance(x, dict) else str(x) for x in items}
        shops = set()
        for line in (settings.split_dir(args.src) / "questions.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line)["id"] in ids:
                shops.add(json.loads(line)["business_id"])
    elif args.shops:
        shops = {s.strip() for s in args.shops.split(",") if s.strip()}
    else:
        splits = yaml.safe_load((PROJECT_ROOT / "evals" / "splits.yaml").read_text(encoding="utf-8"))
        shops = set(splits[args.subset])
    src = settings.split_dir(args.src)
    out = args.out.resolve()
    if out == src.resolve() or src.resolve() in out.parents:
        ap.error("--out must be outside the data directory")
    if out.exists():
        shutil.rmtree(out)
    (out / "data").mkdir(parents=True)
    for name in _SPLIT_FILES:
        if (src / name).is_file():
            shutil.copy2(src / name, out / name)
    kept = []
    for line in (src / "questions.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item["business_id"] in shops and (ids is None or item["id"] in ids):
            kept.append(line)
    (out / "questions.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8")
    for shop in sorted(shops):
        shutil.copytree(src / "data" / shop, out / "data" / shop)
    print(f"{len(kept)} questions, {len(shops)} shops -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
