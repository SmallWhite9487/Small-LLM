@echo off
cd /d "%~dp0"
if not exist "venv_gpu\Scripts\python.exe" (
  echo Python environment not found: venv_gpu\Scripts\python.exe
  echo Create the environment and install the project dependencies first.
  pause
  exit /b 1
)
start http://127.0.0.1:5012
"venv_gpu\Scripts\python.exe" "WorkProgress\4-Deployment\dashboard.py"
if errorlevel 1 pause
