@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"

if defined EP_PYTHON goto ready
if defined CONDA_PREFIX if exist "%CONDA_PREFIX%\python.exe" set "EP_PYTHON=%CONDA_PREFIX%\python.exe"
if defined EP_PYTHON goto ready
if exist "D:\users\anaconda3\envs\robomaster\python.exe" set "EP_PYTHON=D:\users\anaconda3\envs\robomaster\python.exe"
if defined EP_PYTHON goto ready
if exist "C:\yolo\python.exe" set "EP_PYTHON=C:\yolo\python.exe"
if not defined EP_PYTHON set "EP_PYTHON=python"

:ready
"%EP_PYTHON%" -c "import sys,struct; sys.exit(0 if sys.version_info[:2] == (3,8) and struct.calcsize('P') == 8 else 1)"
if errorlevel 1 (
    echo Error: Windows x64 Python 3.8 not found.
    pause
    exit /b 1
)

"%EP_PYTHON%" -u "recenter_gimbal.py" %*
set "EP_EXIT_CODE=%errorlevel%"
if not "%EP_EXIT_CODE%"=="0" (
    echo.
    echo Gimbal recenter failed. Exit code: %EP_EXIT_CODE%
    pause
)
exit /b %EP_EXIT_CODE%
