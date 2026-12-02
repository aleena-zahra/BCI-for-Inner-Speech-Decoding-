# Multi-Runtime Container for V.O.I.C.E. POC 2.0 (Hugging Face Spaces / Render / Docker)
# Runs FastAPI (PyTorch + MNE) on :8000 and Node.js Gateway + Web Dashboard on :7860

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    ML_SERVICE_URL=http://127.0.0.1:8000

# Install Node.js 20 + minimal system libraries for MNE/SciPy
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates gnupg \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first (keeps image fast & lightweight)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy package metadata & source
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY POC_2.0/ ./POC_2.0/

# Install Voice library + deep-learning extras + FastAPI microservice deps
RUN pip install --no-cache-dir -e ".[deep-learning]" \
    && pip install --no-cache-dir -r POC_2.0/requirements.txt

# Ensure writable data directory for non-root Hugging Face Spaces UID 1000
RUN mkdir -p /app/POC_2.0/server/data/uploads \
    && chmod -R 777 /app/POC_2.0/server/data \
    && chmod +x /app/POC_2.0/docker_entrypoint.sh

EXPOSE 7860

CMD ["/app/POC_2.0/docker_entrypoint.sh"]
