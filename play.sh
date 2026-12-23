#!/usr/bin/env bash
# Amelia Project - start the game on Linux (or macOS). Close this terminal, or press Ctrl+C, to quit.
cd "$(dirname "$0")" || exit 1
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

[ -x venv/bin/python ] || { echo "First run - starting setup..."; ./setup.sh || exit 1; }

if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  if command -v ollama >/dev/null 2>&1; then
    echo "Starting Ollama..."
    (nohup ollama serve >/dev/null 2>&1 &)
    for _ in $(seq 1 20); do curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break; sleep 1; done
  fi
fi
curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1 || { echo "Could not reach Ollama. Install it from https://ollama.com/download"; exit 1; }

URL="http://127.0.0.1:8000"
( for _ in $(seq 1 60); do
    if curl -s "$URL/" >/dev/null 2>&1; then
      (command -v xdg-open >/dev/null && xdg-open "$URL") || (command -v open >/dev/null && open "$URL") || true
      exit 0
    fi
    sleep 1
  done ) >/dev/null 2>&1 &

echo
echo "Amelia Project is running at $URL"
echo "Leave this window open while you play. Press Ctrl+C to quit."
echo
code=0
venv/bin/python main.py || code=$?
if [ "$code" -ne 0 ] && [ "$code" -ne 130 ]; then
  echo "The game did not start properly. To see what is missing: venv/bin/python tools/system_check.py"
fi
exit "$code"
