@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
echo ============================================================
echo   Amelia Project - one-time setup
echo ============================================================
echo   (Setup.bat importer   also installs the book importer's libraries)
echo   (Setup.bat art        also sets up picture generation; NVIDIA card)
echo.
set "REQ=requirements.txt"
if /i "%~1"=="importer" set "REQ=requirements-importer.txt"
if /i "%~1"=="art" set "REQ=requirements-importer.txt"
if not defined AMELIA_MODEL set "AMELIA_MODEL=gemma4:e2b"

rem ---- 1. Python 3.12 (3.11 / 3.13 also work) ----
set "PY="
py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY ( py -3.13 --version >nul 2>&1 && set "PY=py -3.13" )
if not defined PY ( py -3.11 --version >nul 2>&1 && set "PY=py -3.11" )
if not defined PY ( python --version >nul 2>&1 && set "PY=python" )
if not defined PY (
  echo Python was not found.
  echo Install Python 3.12 from https://www.python.org/downloads/windows/
  echo IMPORTANT: tick "Add python.exe to PATH" on the first installer screen,
  echo then run this Setup again.
  pause
  exit /b 1
)
echo Using: %PY%

rem ---- 2. Game libraries ----
if not exist venv\Scripts\python.exe (
  echo Creating the game environment...
  %PY% -m venv venv
  if errorlevel 1 ( echo Could not create the environment. & pause & exit /b 1 )
)
echo Installing game libraries from %REQ% (a few minutes, needs internet)...
venv\Scripts\python.exe -m pip install --upgrade pip >nul 2>&1
venv\Scripts\python.exe -m pip install -r %REQ%
if errorlevel 1 (
  echo.
  echo Library install failed. Check your internet connection and run Setup again.
  echo If only the speech libraries failed, the game still runs without voice.
  pause
  exit /b 1
)

rem ---- 2b. Memory model (lets the narrator recall past events by meaning; about 520 MB, one time) ----
echo Downloading the story-memory model (about 520 MB, one time)...
venv\Scripts\python.exe -c "from app.memory.builtin_embedder import ensure_files, resolve_dir; import sys; sys.exit(0 if ensure_files(resolve_dir(None)) else 1)"
if errorlevel 1 echo The memory model did not download. The game will try again when you play; until then it remembers less.

rem ---- 2c. Voices for "Read to me" (about 650 MB, one time) ----
echo Downloading narration voices (about 650 MB, one time)...
venv\Scripts\python.exe tools\fetch_voices.py

rem ---- 2c2. Speech to text (the microphone beside the action line) ----
echo Downloading the speech-to-text model (about 150 MB, one time)...
venv\Scripts\python.exe tools\fetch_speech_model.py

rem ---- 2d. Picture generation (optional, its own environment) ----
if /i "%~1"=="art" (
  venv\Scripts\python.exe tools\setup_art.py
  if errorlevel 1 echo Picture generation was not set up. The rest of the game still works.
)

rem ---- 3. Ollama (runs the narrator AI) ----
where ollama >nul 2>&1
if errorlevel 1 (
  echo.
  echo Ollama is not installed. Download and install it from https://ollama.com/download
  echo then run this Setup again to fetch the narrator model.
  pause
  exit /b 1
)
echo Fetching the narrator model %AMELIA_MODEL% (about 7 GB, once)...
ollama pull %AMELIA_MODEL%
if errorlevel 1 (
  echo Model download failed. Make sure Ollama is running, then run Setup again.
  pause
  exit /b 1
)

echo.
echo Setup complete. Double-click "Play_AmeliaProject.bat" to start.
pause
