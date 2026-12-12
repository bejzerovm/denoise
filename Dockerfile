# syntax=docker/dockerfile:1
# ============================================================================ #
# Backend image — GPU by default, CPU selectable at build time.
#
#   docker build -t denoiser-api .                    # CUDA 12.x (GPU hosts)
#   docker build -t denoiser-api --build-arg TORCH_VARIANT=cpu .   # small CPU image
#
# NOTE for macOS users: NVIDIA CUDA does NOT work in Docker on Apple Silicon.
# Run the service natively there (python + MPS device is auto-selected), or
# use the cpu variant of this image. See README.md.
# ============================================================================ #
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

ARG TORCH_VARIANT=cpu         # "cpu" (default) | "cu124" | "cu121" ...
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_HOME=/tmp/torch

# Only advertise NVIDIA runtime hooks for CUDA builds; harmless otherwise,
# but keeps the default CPU image clean.
RUN if [ "$TORCH_VARIANT" != "cpu" ]; then \
        printf '%s\n' 'NVIDIA_VISIBLE_DEVICES=all' 'NVIDIA_DRIVER_CAPABILITIES=compute,utility' >> /etc/environment; \
    fi

WORKDIR /srv

# PyTorch build: CUDA wheels for GPU hosts, slim CPU wheels otherwise.
RUN if [ "$TORCH_VARIANT" = "cpu" ]; then \
        pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu; \
    else \
        pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/${TORCH_VARIANT}; \
    fi

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY frontend ./frontend
COPY models ./models

# Non-root user, writable log dir
RUN useradd -m appuser && mkdir -p /srv/logs && chown -R appuser:appuser /srv
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
