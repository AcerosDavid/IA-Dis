@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_windows.ps1" %*
if errorlevel 1 (
    echo.
    echo El build fallo. Revisa el mensaje anterior.
    pause
    exit /b 1
)
pause
