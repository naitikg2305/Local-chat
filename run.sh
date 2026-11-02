#!/usr/bin/env bash
# Start the chat app. Boots ollama serve if it isn't already up.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${1:-8080}"
PYTHON=".venv/bin/python"
export OLLAMA_MODELS="/home/naitikg/code/models"

if [[ ! -x "$PYTHON" ]]; then
  echo "virtual environment missing — run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
  echo "starting ollama serve..."
  nohup ollama serve > /tmp/ollama.log 2>&1 &
  for _ in $(seq 1 30); do
    curl -sf http://127.0.0.1:11434/api/version >/dev/null 2>&1 && break
    sleep 1
  done
fi

if ! curl -sf http://127.0.0.1:11434/api/version >/dev/null 2>&1; then
  echo "ollama did not come up — check /tmp/ollama.log" >&2
  exit 1
fi

echo "ollama: $(curl -s http://127.0.0.1:11434/api/version)"
exec "$PYTHON" server.py --port "$PORT"
