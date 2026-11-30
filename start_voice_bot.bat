@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ============================================================
echo   Starting Gym AI Customer Voice Agent - Real-Time Voice Bot
echo   URL: http://localhost:7860
echo ============================================================
.venv\Scripts\python.exe -m gym_support.voice
pause
