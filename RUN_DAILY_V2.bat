@echo off
title MIME V8 — Daily Signals (154 Stocks)
cd /d C:\ClaudeTrading
echo.
echo ====================================================
echo   MIME V8 DAILY SIGNALS — FULL 154-STOCK UNIVERSE
echo   %date% %time%
echo ====================================================
echo.

REM Default: scan all 154 stocks
REM Use --nifty50 for 34 stocks only (faster, ~2 min)
REM Use --extended for 90 stocks (NIFTY50 + NEXT50)

python daily_signals_v2.py %*

echo.
echo ====================================================
echo   DONE. Check daily_output/ for JSON signals.
echo ====================================================
echo.
pause
