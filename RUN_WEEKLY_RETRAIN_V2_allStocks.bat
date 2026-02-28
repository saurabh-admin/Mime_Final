@echo off
echo ============================================================
echo   MIME V8 FULL WEEKLY RETRAIN v2
echo   Trains 3 A2C models + Full pipeline validation
echo   (Regime, GARCH, TailRisk, Drift, Health)
echo ============================================================
echo.

cd /d C:\ClaudeTrading
call mime_env\Scripts\activate

echo Quick retrain (no permutation test)...
echo For full retrain with permutation test, run:
echo   python weekly_retrain_v2.py --full
echo.
python weekly_retrain_v2.py

echo.
echo ============================================================
echo   Complete.
echo ============================================================
pause
