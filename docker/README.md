# DataMate Docker image (organizer guideline layout)

The scoring machine has 2 × RTX 5090 and **no network**. `/data` is mounted read-only and the run
writes to `/result`. The entry point is `/code/predict.sh`. What ships inside the image (`/code`) is
described in `docker/code/README.md`, which becomes `/code/README.md`.

## Build and export

Run these in Bash on a machine with Docker and about 150 GB free:

```bash
bash docker/fetch_model.sh                 # Qwen3-14B-FP8 at the pinned revision, sha256-checked
SOURCE=modelscope bash docker/fetch_model.sh   # same files, faster in Asia
bash docker/build.sh <team_name>           # build, inspect, docker save | gzip, md5, tar size
```

`dist/submit/` then holds three files:
- `zaic2026_datamate_<team>.tar.gz`
- its `.md5`
- `.tar_bytes`: the uncompressed tar size, which must be at most 100 GB.

Upload the `.tar.gz` to Google Drive with a public link. Send the link, the md5 line and the tar
size. Before sending, download the file on another machine and run `md5sum -c`.

## Test the image (scoring command)

```bash
docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
  -v /path/to/public_test:/data:ro -v /path/to/out:/result \
  zaic2026_datamate_<team>:final /code/predict.sh
```

Outputs:

| Path | Content |
|---|---|
| `submission.jsonl` | One line per question, in the order of `questions.jsonl` |
| `logs/<qid>.json` | One-line record: `id`, `answer`, `elapsed_ms`, `thinking`, `code` / `inputs` / `output`, `trace` |
| `timing.json` | Wall time, worker count, timed-out count |
| `work/` | LLM and DuckDB caches (never under `/data`) |
| `vllm.log` | vLLM server log |

The `DATAMATE_*` environment variables exist only for development runs. The organizers run
`predict.sh` with its defaults:
- data parallel 2
- 16 workers
- 5 h 15 min budget

## Rented box without Docker (vast.ai)

`deploy/vast_predict.sh` rebuilds `/code` the same way the Dockerfile does, on the same base image, and
runs `/code/predict.sh`. `deploy/vast_serve.sh` serves the model for local measurements. See the
headers of both scripts and `deploy/pack_vast.sh`.

## Compare two runs

```bash
.venv/Scripts/python evals/compare_runs.py --a <run_a> --b <run_b> --split train
```

Two runs on the same machine must differ by at most 0.03 PA. On 2026-11-09 the rehearsal gave
0.954 and 0.951 on train val.
