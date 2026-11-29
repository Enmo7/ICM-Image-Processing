# Production image of the ICM codec service (CPU only: the entropy coder is sequential).
#   python scripts/demo/export_weights.py          # weights/codec/*.pth + SHA256SUMS
#   docker build -t icm-codec .
#   docker run -p 8000:8000 -e ICM_API_KEY=... -e ICM_DETECTOR=/app/weights/yolo11m.pt \
#              -v /path/to/yolo11m.pt:/app/weights/yolo11m.pt:ro icm-codec
# Not built on the development machine (no Docker there); see service/README.md.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-service.txt .
# CPU wheels of torch: the service never uses a GPU (see icm/machine_codec.py).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1 \
    && pip install -r requirements-service.txt \
    && pip install --no-deps compressai==1.2.8

COPY icm/ icm/
COPY service/ service/
COPY weights/codec/ weights/codec/
RUN sha256sum -c weights/codec/SHA256SUMS --strict --quiet 2>/dev/null \
    || (cd weights/codec && sha256sum -c SHA256SUMS)

# Unprivileged user; the code and weights are read-only to it.
RUN useradd --create-home --uid 10001 icm
USER icm
ENV ICM_WEIGHTS=/app/weights/codec ICM_WORKERS=2
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/healthz').status != 200)"
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
