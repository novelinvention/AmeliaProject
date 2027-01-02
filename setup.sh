#!/usr/bin/env bash
# Amelia Project - one-time setup for Linux (Debian/Ubuntu/Fedora/Arch and friends; also works on macOS).
#   ./setup.sh               play: libraries, memory model, narrator model, voices
#   ./setup.sh --importer    also install the book importer's extra libraries
#   ./setup.sh --no-voices   skip the spoken-narration voices
#   ./setup.sh --art         also set up picture generation (NVIDIA card; implies --importer)
set -u
cd "$(dirname "$0")"
WITH_IMPORTER=0; WITH_VOICES=1; WITH_ART=0
for a in "$@"; do
  case "$a" in --importer) WITH_IMPORTER=1;; --no-voices) WITH_VOICES=0;; --art) WITH_IMPORTER=1; WITH_ART=1;; -h|--help) sed -n 2,7p "$0"; exit 0;; esac
done
MODEL="${AMELIA_MODEL:-gemma4:e2b}"

echo "============================================================"
echo "  Amelia Project - one-time setup"
echo "============================================================"

# 1. Python 3.11-3.13 with venv
PY=""
for c in python3.12 python3.13 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.11, 3.12 or 3.13 was not found."
  echo "  Debian/Ubuntu: sudo apt install python3 python3-venv python3-pip"
  echo "  Fedora:        sudo dnf install python3 python3-pip"
  echo "  Arch:          sudo pacman -S python python-pip"
  exit 1
fi
if ! "$PY" -c 'import venv, ensurepip' 2>/dev/null; then
  echo "Python's venv module is missing. On Debian/Ubuntu: sudo apt install python3-venv"
  exit 1
fi
echo "Using: $($PY --version)"

# 2. Game libraries
[ -x venv/bin/python ] || { echo "Creating the game environment..."; "$PY" -m venv venv || exit 1; }
venv/bin/python -m pip install --quiet --upgrade pip
REQ=requirements.txt; [ "$WITH_IMPORTER" = 1 ] && REQ=requirements-importer.txt
echo "Installing game libraries from $REQ (a few minutes, needs internet)..."
if ! venv/bin/python -m pip install -r "$REQ"; then
  echo "Library install failed. Check your internet connection and run ./setup.sh again."
  echo "If only the speech libraries failed, the game still runs without voice."
  exit 1
fi

# 2b. Memory model (about 520 MB, once)
echo "Downloading the story-memory model (about 520 MB, once)..."
venv/bin/python -c "from app.memory.builtin_embedder import ensure_files, resolve_dir; import sys; sys.exit(0 if ensure_files(resolve_dir(None)) else 1)" \
  || echo "The memory model did not download. The game will try again when you play; until then it remembers less."

# 2c. Voices for "Read to me"
if [ "$WITH_VOICES" = 1 ]; then
  echo "Downloading narration voices (about 650 MB, once; skip with --no-voices)..."
  venv/bin/python tools/fetch_voices.py || true
fi

# 2c2. Speech to text (the microphone beside the action line)
echo "Downloading the speech-to-text model (about 150 MB, once)..."
venv/bin/python tools/fetch_speech_model.py || true

# 2d. Picture generation (optional, its own environment)
if [ "$WITH_ART" = 1 ]; then
  venv/bin/python tools/setup_art.py || echo "Picture generation was not set up. The rest of the game still works."
fi

# 3. Ollama (runs the narrator AI)
if ! command -v ollama >/dev/null 2>&1; then
  echo
  echo "Ollama (the program that runs the narrator AI) is not installed."
  read -r -p "Install it now with the official installer from ollama.com (asks for your password)? [y/N] " ans
  if [ "${ans:-n}" = "y" ] || [ "${ans:-n}" = "Y" ]; then
    curl -fsSL https://ollama.com/install.sh | sh || { echo "Ollama install failed. See https://ollama.com/download"; exit 1; }
  else
    echo "Install it from https://ollama.com/download, then run ./setup.sh again to fetch the narrator model."
    exit 1
  fi
fi
if ! curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  echo "Starting Ollama..."
  (nohup ollama serve >/dev/null 2>&1 &)
  for _ in $(seq 1 20); do curl -s http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break; sleep 1; done
fi
echo "Fetching the narrator model $MODEL (about 7 GB, once)..."
ollama pull "$MODEL" || { echo "Model download failed. Make sure Ollama is running, then run ./setup.sh again."; exit 1; }

echo
echo "Setup complete. Run ./play.sh to start."
