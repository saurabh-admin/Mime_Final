@echo off
title MIME V8 — Daily Signals
echo.
echo ============================================
echo   MIME V8 — Generating Tomorrow's Signals
echo ============================================
echo.

cd /d "%~dp0"
call mime_env\Scripts\activate

echo Running daily analysis...
echo.
python daily_signals.py

echo.
echo ============================================
echo   Done! Check the output above.
echo ============================================
echo.
pause
