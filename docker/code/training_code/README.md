# Training code

**No training, fine-tuning or training-data generation was performed for this solution.**

- The only model, `Qwen/Qwen3-14B-FP8` (revision `9a283b4a5efbc09ce247e0ae5b02b744739e525a`,
  Apache-2.0), is used exactly as released. Its files, sizes and SHA-256 checksums are listed in
  `data_manifest.json`; the same files are packaged under `/code/models/Qwen3-14B-FP8`.
- There are no adapters, checkpoints, optimizer states or generated datasets.
- The prompts' few-shot examples are hand-written in the source code (`/code/src/datamate/...`,
  e.g. `query/prompts.py`, `query/ext/prompts.py`, `agent/judge.py`). A test in the repository
  checks that none of them is close to a train or public question (similarity below 0.80).
- The solution was developed and measured on the provided training split (questions with
  answers), with business-level dev / val / holdout splits (`/code/evals/splits.yaml`).
