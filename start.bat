@echo off
REM LEAP-RAG for Windows: double-click this file (or run it in a terminal).
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 start.py %*
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Python is not installed. Install Python 3.12 from https://www.python.org/downloads/
        echo and tick "Add python.exe to PATH" during setup. Then double-click start.bat again.
        pause
        exit /b 1
    )
    python start.py %*
)
if errorlevel 1 pause
