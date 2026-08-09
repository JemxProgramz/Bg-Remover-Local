@echo off
setlocal
cd /d "%~dp0"
title JEMX BG REMOVER - IMAGE ENHANCER

echo.
echo  JEMX BG REMOVER / ENHANCER
echo  GPU IMAGE PRODUCTION SUITE
echo  ==========================
echo.

python -c "import jemx_bg, rich, rembg, onnxruntime, PIL" >nul 2>&1
if errorlevel 1 (
    echo  Setting up required packages...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo  ERROR: Dependency installation failed.
        echo  See README.md for manual setup instructions.
        pause
        exit /b 1
    )
)

set "NUMBA_CACHE_DIR=%~dp0.numba_cache"
set "U2NET_HOME=%~dp0.u2net"
python -m jemx_bg --menu %*

echo.
if errorlevel 1 (
    echo  JEMX BG stopped with an error. See README.md.
    pause
)
