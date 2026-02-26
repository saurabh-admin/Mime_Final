@echo off
title MIME V8 — Weekly Retrain
echo.
echo ============================================
echo   MIME V8 — Weekly Model Retrain
echo   This will take 15-30 minutes.
echo ============================================
echo.

cd /d "%~dp0"
call mime_env\Scripts\activate

echo Starting retrain...
echo.
python weekly_retrain.py

echo.
echo ============================================
echo   Retrain complete!
echo ============================================
echo.
pause
