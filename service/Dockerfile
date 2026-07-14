# HuggingFace-Space-shaped image (Docker SDK, port 7860, /data volume).
# Build context must be this service/ directory:
#   docker build -t arbitrage-os -f service/Dockerfile service/
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app/service

ENV ARBITRAGE_OS_DATA_DIR=/data
ENV VAULT_DIR=/data/vault
RUN mkdir -p /data
VOLUME ["/data"]

EXPOSE 7860
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "7860", "--app-dir", "/app"]
