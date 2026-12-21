@echo off
cd /d "%~dp0"
echo This erases all saved games and characters and starts fresh.
choice /m "Are you sure"
if errorlevel 2 exit /b
del /q data\dnd.db data\dnd.db-wal data\dnd.db-shm 2>nul
rmdir /s /q data\tts\cache 2>nul
rmdir /s /q data\chroma 2>nul
echo Done. Run "Play_AmeliaProject.bat" for a fresh game.
pause
