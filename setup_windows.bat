@echo off
REM One-time setup on Windows: creates a virtual environment and installs everything.
REM Needs Python 3.10, 3.11 or 3.12. Newer versions (3.13+) do not have all the packages yet.
cd /d "%~dp0"

set "PY="
py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY ( py -3.11 --version >nul 2>&1 && set "PY=py -3.11" )
if not defined PY ( py -3.10 --version >nul 2>&1 && set "PY=py -3.10" )
if not defined PY (
  echo Python 3.10-3.12 was not found.
  echo Install Python 3.12 from python.org and tick "Add Python to PATH", then run this file again.
  pause
  exit /b 1
)

echo Using: %PY%
if exist .venv (
  echo Removing the old .venv folder so it is rebuilt with the right Python...
  rmdir /s /q .venv
)
%PY% -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
.venv\Scripts\python.exe --version
echo Setup finished. Double-click run_app_windows.bat to start FireSight.
pause
