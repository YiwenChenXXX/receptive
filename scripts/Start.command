#!/bin/zsh
cd "$(dirname "$0")/.."
if curl -fsS http://127.0.0.1:8765/results >/dev/null 2>&1; then
  open http://127.0.0.1:8765/
else
  (until curl -fsS http://127.0.0.1:8765/results >/dev/null 2>&1; do sleep 1; done; open http://127.0.0.1:8765/) &
  watcher=$!
  .venv/bin/python -m uvicorn backend.api:app --port 8765
  kill "$watcher" 2>/dev/null
fi
