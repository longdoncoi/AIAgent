# syntax=docker/dockerfile:1.7
# Standalone production image for the AIAgent PEFT microservice.
# Build target:
#   - cpu (default): lightweight control plane, validator, estimator, registry & API
#   - gpu: adds torch/transformers/peft/trl/accelerate/safetensors/bitsandbytes
# For strict air-gapped / supply-chain reproducible builds, compile a hash-pinned
# lockfile with `uv export` / `pip-compile --generate-hashes` and pass it in CI.

ARG PYTHON_BASE=python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

FROM ${PYTHON_BASE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false

RUN python -m venv "$VIRTUAL_ENV"
WORKDIR /app

FROM base AS deps-cpu
COPY src/agentic/PEFT/pyproject.toml /app/src/agentic/PEFT/pyproject.toml
RUN python -c "import subprocess, sys, tomllib; deps = tomllib.load(open('/app/src/agentic/PEFT/pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', *deps])"

FROM deps-cpu AS deps-gpu
ARG INSTALL_QLORA=true
# Optional override, e.g. https://download.pytorch.org/whl/cu124 or .../cpu
ARG PYTORCH_INDEX_URL=""
ENV INSTALL_QLORA="${INSTALL_QLORA}" \
    PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL}"
RUN python -c "import os, subprocess, sys, tomllib; opt = tomllib.load(open('/app/src/agentic/PEFT/pyproject.toml', 'rb'))['project']['optional-dependencies']; torch_idx = os.environ.get('PYTORCH_INDEX_URL', '').strip(); extra_idx = ['--extra-index-url', torch_idx] if torch_idx else []; qlora = opt['qlora'] if os.environ.get('INSTALL_QLORA', 'true').lower() == 'true' else []; pkgs = [*opt['train'], *opt['otel'], *qlora]; subprocess.check_call([sys.executable, '-m', 'pip', 'install', *extra_idx, *pkgs])"

FROM ${PYTHON_BASE} AS runtime-base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    TRITON_CACHE_DIR=/tmp/triton \
    TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
    HF_HOME=/data/peft/.hf_cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PEFT_STORAGE__ROOT_DIR=/data/peft \
    PEFT_HOST=0.0.0.0 \
    PEFT_PORT=8090

WORKDIR /app
RUN mkdir -p /data/peft /app/src/agentic && \
    touch /app/src/__init__.py /app/src/agentic/__init__.py && \
    chown -R 65532:65532 /data/peft /app

COPY --chown=65532:65532 src/agentic/PEFT /app/src/agentic/PEFT

USER 65532:65532
EXPOSE 8090

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/healthz', timeout=5)"]

CMD ["python", "-m", "src.agentic.PEFT.main"]

FROM runtime-base AS gpu
COPY --from=deps-gpu --chown=65532:65532 /opt/venv /opt/venv

FROM runtime-base AS cpu
COPY --from=deps-cpu --chown=65532:65532 /opt/venv /opt/venv
