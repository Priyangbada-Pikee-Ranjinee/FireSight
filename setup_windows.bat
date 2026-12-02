@echo off
REM One-time setup on Windows: creates a virtual environment and installs everything.
cd /d "%~dp0"
python -m venv .venv || (echo Python not found. Install Python 3.10-3.12 from python.org and tick "Add to PATH". & pause & exit /b 1)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup finished. Double-click run_app_windows.bat to start FireSight.
pause
