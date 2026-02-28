@echo off
title MIME V8 — Walk-Forward Backtest
cd /d C:\ClaudeTrading
echo.
echo ====================================================
echo   MIME V8 — WALK-FORWARD BACKTEST
echo   Train on 2020-2024, Test on 2025
echo   %date% %time%
echo ====================================================
echo.
echo [1] Train 2020-2024, Test 2025-today (RECOMMENDED)
echo [2] Train 2008-2025, Test 2025-today (17Y train)
echo [3] Train 2020-2023, Test 2024-2025 (2Y out-of-sample)
echo [4] Custom date range
echo.
set /p choice="Select (1-4): "

if "%choice%"=="1" (
    python weekly_retrain_v2.py --from-date 2020-01-01 --to-date 2024-12-31 --walkforward --full
) else if "%choice%"=="2" (
    python weekly_retrain_v2.py --from-date 2008-01-01 --to-date 2025-12-31 --walkforward --full
) else if "%choice%"=="3" (
    python weekly_retrain_v2.py --from-date 2020-01-01 --to-date 2023-12-31 --walkforward --test-end 2025-02-28 --full
) else if "%choice%"=="4" (
    set /p from_d="Train start (YYYY-MM-DD): "
    set /p to_d="Train end (YYYY-MM-DD): "
    set /p test_d="Test end (YYYY-MM-DD, or press Enter for today): "
    if "%test_d%"=="" (
        python weekly_retrain_v2.py --from-date %from_d% --to-date %to_d% --walkforward --full
    ) else (
        python weekly_retrain_v2.py --from-date %from_d% --to-date %to_d% --walkforward --test-end %test_d% --full
    )
)

echo.
echo ====================================================
echo   DONE. Check data_cache/walkforward_results.json
echo ====================================================
pause
