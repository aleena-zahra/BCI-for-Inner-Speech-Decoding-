#!/bin/sh
set -e

# Start Python FastAPI ML Microservice on internal port 8000
cd /app/POC_2.0/ml_service
uvicorn main:app --host 127.0.0.1 --port 8000 &

# Wait for FastAPI + PyTorch/MNE to finish booting (up to 30s) before binding $PORT
for i in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8000/ml/health >/dev/null 2>&1; then
    echo "[V.O.I.C.E.] FastAPI ML service ready after ${i}s"
    break
  fi
  sleep 1
done

# Launch Node.js Gateway & Web Dashboard on $PORT (7860 or Render $PORT)
cd /app/POC_2.0/server
exec node standalone_server.mjs
