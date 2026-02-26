@echo off
REM ╔══════════════════════════════════════════════════════════════╗
REM ║  Register MIME server as a Windows Scheduled Task            ║
REM ║  Starts automatically at login — runs during market hours    ║
REM ║  Run this script AS ADMINISTRATOR once                       ║
REM ╚══════════════════════════════════════════════════════════════╝

echo.
echo ============================================
echo   MIME Auto-Start Setup (requires Admin)
echo ============================================
echo.

REM ── Get current directory ────────────────────────────────────
set "REPO_DIR=%~dp0"
set "REPO_DIR=%REPO_DIR:~0,-1%"

REM ── Check admin privileges ───────────────────────────────────
net session >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] This script requires Administrator privileges.
    echo         Right-click and select "Run as administrator"
    pause
    exit /b 1
)

REM ── Find Python path ─────────────────────────────────────────
for /f "tokens=*" %%i in ('where python') do set "PYTHON_PATH=%%i" & goto :found
:found
echo [OK] Python: %PYTHON_PATH%
echo [OK] Repo:   %REPO_DIR%

REM ── Create the VBS wrapper (runs without visible window) ─────
(
echo Set objShell = CreateObject^("WScript.Shell"^)
echo objShell.CurrentDirectory = "%REPO_DIR%"
echo objShell.Run "cmd /c ""%PYTHON_PATH%"" main.py > paper_trading_data\server.log 2>&1", 0, False
) > "%REPO_DIR%\start_mime_hidden.vbs"
echo [OK] Created hidden launcher: start_mime_hidden.vbs

REM ── Create scheduled task ────────────────────────────────────
schtasks /delete /tn "MIME_TradingServer" /f >nul 2>&1

schtasks /create ^
    /tn "MIME_TradingServer" ^
    /tr "wscript.exe \"%REPO_DIR%\start_mime_hidden.vbs\"" ^
    /sc ONLOGON ^
    /rl HIGHEST ^
    /f

if %ERRORLEVEL%==0 (
    echo [OK] Scheduled task "MIME_TradingServer" created
    echo     Server will auto-start at every login
) else (
    echo [WARNING] Failed to create scheduled task
    echo          You can start manually with start_server.bat
)

echo.
echo ============================================
echo   AUTO-START CONFIGURED
echo ============================================
echo.
echo The MIME server will now start automatically when you log in.
echo Server logs: %REPO_DIR%\paper_trading_data\server.log
echo.
echo TO MANAGE:
echo   Start now:     schtasks /run /tn "MIME_TradingServer"
echo   Stop:          taskkill /f /im python.exe (kills ALL python)
echo   Disable:       schtasks /change /tn "MIME_TradingServer" /disable
echo   Remove:        schtasks /delete /tn "MIME_TradingServer" /f
echo.
echo SAFER STOP (only kills MIME server):
echo   1. curl -X POST http://localhost:8000/paper/stop
echo   2. Then close the terminal or use Task Manager
echo.
pause
