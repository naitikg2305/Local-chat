#!/usr/bin/env bash
# Start the chat app. Boots ollama serve if it isn't already up.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${1:-8080}"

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
exec python3 server.py --port "$PORT"
