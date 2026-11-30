# syntax=docker/dockerfile:1
# One image for both RunPod Serverless endpoints; the SLM_HANDLER env var (train | serve) picks the handler.
#
# Build from the project root. RunPod GPUs are x86_64, so build for linux/amd64 even on an Apple Silicon Mac:
#   docker buildx build --platform linux/amd64 -f worker/Dockerfile -t <registry>/slm:0.1 --push .
#
# torch CUDA wheels bundle the CUDA runtime, so a slim Python base is enough (the host provides the driver).
# cu126 is used on purpose: it runs on older host drivers than the CUDA 13.x builds, so more RunPod GPUs qualify.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app \
    SLM_DATA_ROOT=/runpod-volume \
    HF_HOME=/runpod-volume/.hf_cache

WORKDIR /app

# A C compiler lets torch.compile build fused GPU kernels (Triton); without one, training runs uncompiled.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*

COPY worker/requirements.txt /tmp/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1 \
 && pip install -r /tmp/requirements.txt

COPY slm/ slm/
COPY configs/ configs/
COPY eval/prompts.txt eval/prompts.txt
COPY worker/ worker/

# Least privilege: run as a non-root user. If training fails with PermissionError writing to
# /runpod-volume, rebuild with:  --build-arg RUN_AS=root
ARG RUN_AS=app
RUN useradd --create-home --uid 1000 app && chmod +x worker/start.sh
USER ${RUN_AS}

CMD ["/app/worker/start.sh"]
