@echo off
cd /d "%~dp0"
echo Starting TrapNet on http://localhost:8000 ...
start "" http://localhost:8000
"%~dp0.venv\Scripts\python.exe" -m uvicorn app:app --host 0.0.0.0 --port 8000
