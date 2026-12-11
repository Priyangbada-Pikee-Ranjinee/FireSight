@echo off
REM Starts the FireSight web app. Keep this window open while you use the app.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo The environment is missing. Double-click setup_windows.bat first.
  pause
  exit /b 1
)
REM Open the browser after 15 seconds, when the server has finished loading the models.
start "" cmd /c "timeout /t 15 >nul & start http://127.0.0.1:5000"
.venv\Scripts\python.exe app\server.py
pause
