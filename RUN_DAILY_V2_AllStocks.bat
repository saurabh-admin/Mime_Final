@echo off
echo ============================================================
echo   MIME V8 FULL PIPELINE — Daily Signals v2
echo   11-Gate AetherNEXUS + MacroGuard + Neural Net Ensemble
echo ============================================================
echo.

cd /d C:\ClaudeTrading
call mime_env\Scripts\activate

echo Running full 11-gate pipeline...
echo.
python daily_signals_v2.py

echo.
echo ============================================================
echo   Complete. Check daily_output\ for JSON results.
echo ============================================================
pause
