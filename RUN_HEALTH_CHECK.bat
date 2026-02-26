@echo off
title MIME V8 — Health Check
cd /d "%~dp0"
call mime_env\Scripts\activate
python model_health.py
echo.
pause
