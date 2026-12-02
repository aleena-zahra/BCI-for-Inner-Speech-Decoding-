#!/bin/sh
set -e

# Start Python FastAPI ML Microservice on internal port 8000
cd /app/POC_2.0/ml_service
uvicorn main:app --host 127.0.0.1 --port 8000 &

# Wait briefly for ML service startup, then launch Node.js Gateway & Web Dashboard on $PORT (7860)
sleep 2
cd /app/POC_2.0/server
exec node standalone_server.mjs
