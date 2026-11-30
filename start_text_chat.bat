@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ============================================================
echo   Starting Gym AI Customer Voice Agent - Web Text Chat
echo   URL: http://127.0.0.1:8000
echo ============================================================
.venv\Scripts\python.exe -m gym_support.server
pause
