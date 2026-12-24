FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ ./configs/
COPY src/ ./src/
COPY api/ ./api/
COPY web/ ./web/
COPY scripts/ ./scripts/
COPY models/README.md ./models/README.md
COPY models/registry.json ./models/registry.json
COPY data/README.md ./data/README.md

# Mount trained weights (e.g. models/full_dataset/best.pt) and logs via volume in docker-compose.yml
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["python", "scripts/run_backend.py", "--host", "0.0.0.0", "--port", "8000"]
