#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
.venv/bin/python -m uvicorn finexplain.api:app --host 127.0.0.1 --port 8000 &
api=$!
trap 'kill "$api" 2>/dev/null || true' EXIT
until curl -fs http://127.0.0.1:8000/metrics >/dev/null; do
  kill -0 "$api" || exit 1
  sleep 1
done
.venv/bin/python -m streamlit run app.py --server.address "${UI_HOST:-127.0.0.1}" --server.port 8501 --server.headless true --browser.gatherUsageStats false
