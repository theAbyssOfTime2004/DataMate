# DataMate offline image (Zalo AI Challenge 2026), organizer layout: /code/predict.sh.
# Scoring command (docker guideline section 10):
#   docker run --rm --gpus '"device=0,1"' --network none --shm-size=16g --entrypoint bash \
#     -v /path/to/test:/data:ro -v /path/to/out:/result zaic2026_datamate_<team>:final /code/predict.sh
# Build: bash docker/build.sh <team>   (weights first: bash docker/fetch_model.sh)
#
# Base: vllm/vllm-openai:v0.32.0 instead of the guideline's recommended v0.10.1.1. The
# guideline allows any base that runs RTX 5090 / compute capability 12.0; every
# measurement of this solution (dev, val, the 2 x 5090 rehearsal, public 0.739) ran on
# v0.32.0, so a different vLLM would change the model's outputs.
ARG VLLM_IMAGE=vllm/vllm-openai:v0.32.0
FROM ${VLLM_IMAGE}

# A plain `docker run` starts predict.sh, not the vLLM server of the base image.
ENTRYPOINT []

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    NCCL_P2P_DISABLE=1 \
    PYTHONPATH=/code/src:/code \
    DATAMATE_PROJECT_ROOT=/code

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code
COPY docker/requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir -r /code/requirements.txt

# Weights first (largest layer, cached when code changes). Not in git: docker/fetch_model.sh.
COPY docker/models/ /code/models/
COPY docker/code/training_code/ /code/training_code/
COPY docker/code/README.md /code/README.md
COPY docker/predict.sh /code/predict.sh
COPY rules/ /code/rules/
COPY evals/ /code/evals/
COPY src/ /code/src/
RUN chmod +x /code/predict.sh \
    && python3 -c "import duckdb, vllm, datamate.predict; print('ok vllm', vllm.__version__)" \
    && test -f /code/models/Qwen3-14B-FP8/config.json

CMD ["bash", "/code/predict.sh"]
