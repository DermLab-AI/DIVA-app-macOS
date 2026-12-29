@echo off
rem Launch DIVA. Creates a local Python environment on first run, and updates it when requirements.txt changes.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo Setting up Python environment, one moment...
    python -m venv .venv
)
fc /b requirements.txt .venv\installed-requirements.txt >nul 2>&1
if errorlevel 1 (
    echo Installing packages, one moment...
    .venv\Scripts\python -m pip install -r requirements.txt && copy /y requirements.txt .venv\installed-requirements.txt >nul
)
rem pythonw has no console window; start returns at once so this window closes. Errors go to the session log.
start "" ".venv\Scripts\pythonw.exe" -m workbench
