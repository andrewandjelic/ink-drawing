@echo off
REM One-time setup. Double-click this file, wait until it says "All done", then close the window.
REM Installs everything into a ".venv" folder right here. The only other change is uv (a small
REM Python installer) in your user folder, if it isn't there yet.
setlocal
cd /d "%~dp0"
title Ink Drawing setup
echo Setting up Ink Drawing. This needs internet and takes 5-15 minutes the first time.
echo.

if /I not "%PROCESSOR_ARCHITECTURE%"=="AMD64" (
  echo Sorry: this tool needs 64-bit Windows on an Intel or AMD processor.
  pause & exit /b 1
)

set "PATH=%USERPROFILE%\.local\bin;%PATH%"
REM Windows without Developer Mode can't make symlinks; Hugging Face copies files instead and
REM would print a long, harmless warning per model. Hide it.
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
where uv >nul 2>nul
if errorlevel 1 (
  echo Step 1/3: installing uv...
  powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  if errorlevel 1 goto :fail
) else (
  echo Step 1/3: uv already installed.
)

echo Step 2/3: installing Python and libraries (about 1 GB)...
uv venv --python 3.12 --allow-existing .venv || goto :fail
uv pip install --python .venv\Scripts\python.exe -r requirements.txt || goto :fail

REM NVIDIA card? Swap in the GPU build of PyTorch (much faster). The driver's CUDA version
REM picks the build: 13.x drivers (incl. RTX 50-series) get cu130, older ones cu126.
where nvidia-smi >nul 2>nul || goto :models
set CUDAMAJOR=0
for /f "delims=" %%v in ('powershell -NoProfile -Command "$m = (nvidia-smi) -join ' ' | Select-String -Pattern 'CUDA (UMD )?Version:\s*(\d+)'; if ($m) { $m.Matches[0].Groups[2].Value } else { 0 }"') do set CUDAMAJOR=%%v
set CUDATAG=cu126
if %CUDAMAJOR% GEQ 13 set CUDATAG=cu130
echo NVIDIA graphics card found: installing the GPU build of PyTorch (%CUDATAG%, about 2.5 GB)...
uv pip install --python .venv\Scripts\python.exe "torch==2.12.1+%CUDATAG%" --extra-index-url https://download.pytorch.org/whl/%CUDATAG% --index-strategy unsafe-best-match || echo GPU build failed, staying on the CPU build.

:models

echo Step 3/3: downloading the AI models (about 1.3 GB)...
.venv\Scripts\python.exe -c "import ink; ink.warmup()" || goto :fail

echo.
echo All done. Close this window, then double-click "Ink Drawing.bat" to start.
pause
exit /b 0

:fail
echo.
echo Something went wrong (see the messages above). Check your internet connection and try again.
pause
exit /b 1
