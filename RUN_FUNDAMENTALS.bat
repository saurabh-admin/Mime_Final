@echo off
title MIME V8 — Fundamental Scan (154 Stocks)
cd /d C:\ClaudeTrading
echo.
echo ====================================================
echo   MIME V8 FUNDAMENTAL ANALYSIS — 154 STOCKS
echo   ~15-20 minutes (yfinance API calls)
echo   %date% %time%
echo ====================================================
echo.

python fundamental_engine.py

echo.
echo ====================================================
echo   DONE. Cache saved to data_cache/fundamentals.json
echo ====================================================
echo.
pause
