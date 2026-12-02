@echo off
REM Double-click to open the ink drawing tool in your browser. Close this window to stop it.
cd /d "%~dp0"
title Ink Drawing
if not exist ".venv\Scripts\python.exe" (
  echo Not installed yet: double-click "Install.bat" first.
  pause & exit /b 1
)
echo Starting... your browser will open in a few seconds. Keep this window open while you use it.
.venv\Scripts\python.exe app.py --open
if errorlevel 1 pause
