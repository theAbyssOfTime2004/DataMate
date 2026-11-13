# DataMate solution (Zalo AI Challenge 2026)

Answers Vietnamese questions about a small shop's messy files (Excel / CSV / SQLite) offline.
Every number is computed by code (DuckDB SQL over a cleaned copy of the shop's data). The language
model reads files, questions and the rulebook, and writes specs or read-only SQL; the answer value
always comes from executing that code. When a step is not confident, the question is abstained.

## Run

```bash
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
  -v /path/to/test:/data:ro -v /path/to/out:/result zaic2026_datamate_<team>:final /code/predict.sh
```

`/code/predict.sh` takes no arguments and has fixed defaults:
- Qwen3-14B-FP8 on vLLM, one copy per GPU (data parallel 2), 16 questions at a time.
- Greedy decoding (temperature 0), fixed seed.
- A time budget of 5 h 15 min. Questions not started by then are written as abstain.

What it does:
1. Starts vLLM on `127.0.0.1:8000` and waits until it is ready.
2. Runs `python3 -m datamate.predict --data-dir /data --out-dir /result`.
3. Checks the submission format.

If vLLM cannot start, it writes an all-abstain `submission.jsonl`. `/data` is never written; caches go
to `/result/work/`.

Measured on a rented 2 × RTX 5090, with this image's install and entrypoint and empty caches:
- 1000 public questions in 58 min (41 min with the agent fallback off).
- 631 train-val questions in 21 min; two runs gave PA 0.953 and 0.940.
- Model loading takes about 2–3 min.

## Approach

1. **Mapping (per business).** The model sees each sheet's headers, sample rows and the README. It
   maps columns to a canonical schema: orders, order lines, products, customers, payments, debts,
   purchases, stock, lots, prices, expenses, deliveries, and extra text/number columns. Validators
   check the mapping (types, coverage, line shape). A field that fails a check is dropped
   (quarantined), and questions that need it are abstained.
2. **ETL** (`src/datamate/etl/`) builds a DuckDB database from the mapping:
   - Parses Vietnamese money, numbers and dates (e.g. `55.000đ`, `25k`, Excel serial dates, day/month
     order).
   - Applies unit conversions from catalogs or the README.
   - Splits item + add-on cells.
   - Keeps order-level adjustment lines (voucher, points, shipping fee) out of goods.
   - Removes duplicated export rows.
3. **Rulebook → configuration.** The model classifies each rulebook row of the run's split. Rows
   that set a known option (statuses counted as revenue, week start, Tết range, rounding, …) become
   settings. The other rows stay as text notes for the blocks below.
4. **Question parsing.**
   - Two votes of the model turn the question into a typed query spec (metric, period, filters,
     grouping). The votes must agree.
   - Periods are resolved by code (`src/datamate/timeres/`) with the rulebook's date rules and the
     solar–lunar calendar.
   - Questions outside the main metrics go to extension families (customers, debt, stock, lots,
     profit, deliveries, prices, …). A yes/no verifier checks a plain description of the spec
     against the question.
   - Questions the fast pass abstains on get one more parse with Qwen3 thinking on.
5. **Compute.** `src/datamate/metrics/` answers the spec with SQL over the canonical tables, and
   formats it as the answer type the rulebook asks for.
6. **Other blocks.** Each runs only for questions the steps above could not answer, and has its own
   checks:
   - Ranking terms the rulebook defines.
   - Record-unit counts.
   - Extra sales-book columns.
   - Opinion questions (unanswerable).
   - Groups or customer attributes the shop does not record (unanswerable).
7. **Abstain** whenever any of these fail: votes disagree, a verifier is not confident, a needed
   field was quarantined, or the data cannot support the answer.

8. **Agent fallback** (`src/datamate/agent/`, on in `predict.sh`). A question the steps above
   abstain on for certain reasons (out of scope, low-confidence verifier, parse error, disagreeing
   votes) goes to a read-only SQL loop: the model writes SELECT queries over the shop's DuckDB
   database and cites the rulebook row it uses. Two runs with different prompt orders must give the
   same answer, and a yes/no judge (probability >= 0.9) checks the answer, query and cited rule;
   otherwise the question is abstained.
9. **New-term gate** (on in `predict.sh`). `rules/known_rows.json` lists the rule rows of the train
   rulebook (folded names and words, for comparison only; never in a prompt). When a question asks
   about a row of `/data/rulebook.md` that is not among them, or has the same name with another
   definition, the fixed pipeline's answer is not used: the question goes to the agent, else it is
   abstained.

There is no logic keyed on business or question identifiers.

## Models

| Name | Source | Revision | First released | License | Parameters |
|---|---|---|---|---|---|
| Qwen3-14B-FP8 | https://huggingface.co/Qwen/Qwen3-14B-FP8 | `9a283b4a5efbc09ce247e0ae5b02b744739e525a` | 2025-04-28 | Apache-2.0 | 14.8B |

This is the only model used at inference. There is no embedding, reranker or classifier model.
Files and SHA-256 checksums are in `training_code/data_manifest.json`.

## Data

- No training, fine-tuning or data generation was performed (see `training_code/README.md`).
- Development and measurement used the provided training split, split by business into dev, val
  and holdout (`evals/splits.yaml`).
- Few-shot examples in the prompts are hand-written.
- The rulebook used at run time is always the one in `/data`. No other split's rulebook is packaged.

## Logs

`/result/logs/<id>.json` holds one record per question, on one line:
- `id`.
- `answer`: type and value.
- `elapsed_ms`.
- `thinking`: the model's reasoning text of each call that produced any, verbatim and in call order.
  It is `null` when no call reasoned; most calls run with thinking off.
- `code` / `inputs` / `output`: the executed SQL or the packaged engine function, its spec, and the
  value.
- `llm_calls`: every model call of the question.
- `trace`: the full pipeline trace.

`/result/timing.json` holds wall time and per-question times.

## Layout

```
/code/predict.sh        entry point
/code/src/datamate/     inference code (mapping, etl, query, metrics, systems, agent, llm)
/code/models/           Qwen3-14B-FP8 weights
/code/rules/            known_rows.json (train rule rows, for the new-term gate) and reference settings for tests; run time reads /data/rulebook.md
/code/evals/            submission checker, business splits
/code/training_code/    README + data_manifest.json (no training)
/code/requirements.txt  pinned extra dependencies (base image vllm/vllm-openai:v0.32.0)
```
