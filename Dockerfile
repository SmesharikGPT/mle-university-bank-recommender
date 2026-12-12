FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir -r requirements-api.txt

COPY bank_reco/ bank_reco/
COPY models/model.bin models/model.bin

ENV OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).close()"]

CMD ["python", "-m", "uvicorn", "bank_reco.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
