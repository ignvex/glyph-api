FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 XDG_CACHE_HOME=/tmp
WORKDIR /app
RUN set -eu; \
    set -- libjemalloc2 libgl1 libglib2.0-0 libgomp1 ocl-icd-libopencl1; \
    if [ "$(dpkg --print-architecture)" = amd64 ]; then set -- "$@" intel-opencl-icd; fi; \
    apt-get update && apt-get install -y --no-install-recommends "$@" \
    && lib="$(dpkg-query -L libjemalloc2 | grep '/libjemalloc[.]so[.]2$')" \
    && test -f "$lib" \
    && ln -s "$lib" /usr/local/lib/libjemalloc.so.2 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.21,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache -r pyproject.toml
ENV LD_PRELOAD=/usr/local/lib/libjemalloc.so.2 \
    MALLOC_CONF=background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:0 \
    MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=65536
RUN python -c "import ctypes; ctypes.CDLL(None).mallctl"
COPY main.py ./
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import ProxyHandler, build_opener; build_opener(ProxyHandler({})).open('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
