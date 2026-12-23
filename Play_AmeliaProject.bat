@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
title Amelia Project - close this window to quit

if not exist venv\Scripts\python.exe (
  echo First run - starting setup...
  call Setup.bat
  if not exist venv\Scripts\python.exe exit /b 1
)

rem ---- make sure Ollama is up ----
curl -s http://127.0.0.1:11434/api/tags >nul 2>&1
if errorlevel 1 (
  echo Starting Ollama...
  start "" /min ollama serve
  for /l %%i in (1,1,20) do (
    curl -s http://127.0.0.1:11434/api/tags >nul 2>&1 && goto :ollama_ok
    timeout /t 1 >nul
  )
  echo Could not start Ollama. Install it from https://ollama.com/download
  pause
  exit /b 1
)
:ollama_ok

rem ---- open the browser once the game answers ----
start "" /min cmd /c "for /l %%i in (1,1,60) do (curl -s http://127.0.0.1:8000/ >nul 2>&1 && (start http://127.0.0.1:8000 & exit) & timeout /t 1 >nul)"

echo.
echo Amelia Project is running at http://127.0.0.1:8000
echo Leave this window open while you play. Close it to quit.
echo.
venv\Scripts\python.exe main.py
if errorlevel 1 echo The game did not start properly. To see what is missing: venv\Scripts\python.exe tools\system_check.py
pause
