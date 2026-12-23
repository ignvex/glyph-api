FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 XDG_CACHE_HOME=/tmp
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
        intel-opencl-icd libgl1 libglib2.0-0 libgomp1 ocl-icd-libopencl1 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.21,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache -r pyproject.toml
COPY main.py ./
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import ProxyHandler, build_opener; build_opener(ProxyHandler({})).open('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
