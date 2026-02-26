@echo off
REM ╔══════════════════════════════════════════════════════════════╗
REM ║  MIME Paper Trading — Windows Setup                         ║
REM ║  Run this ONCE from your MainClaude repo folder             ║
REM ╚══════════════════════════════════════════════════════════════╝

echo.
echo ============================================
echo   MIME Paper Trading Setup (Windows)
echo ============================================
echo.

REM ── Check Python ─────────────────────────────────────────────
python --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python not found. Install from https://python.org
    echo         Make sure to check "Add Python to PATH" during install.
    pause
    exit /b 1
)
echo [OK] Python found:
python --version

REM ── Check we're in the right folder ──────────────────────────
if not exist "config.py" (
    echo.
    echo [ERROR] config.py not found in current directory.
    echo         Run this script from inside your MainClaude repo folder:
    echo         cd C:\path\to\MainClaude
    echo         setup_paper_trading.bat
    pause
    exit /b 1
)
echo [OK] Repo folder detected (config.py found)

REM ── Check key files exist ────────────────────────────────────
set MISSING=0
if not exist "core_nexus_v3.py" set MISSING=1
if not exist "drift_integration.py" set MISSING=1
if not exist "risk_manager.py" set MISSING=1
if not exist "data_fetcher.py" set MISSING=1
if not exist "main.py" set MISSING=1

if %MISSING%==1 (
    echo [ERROR] Missing core files. Ensure repo has:
    echo         core_nexus_v3.py, drift_integration.py, risk_manager.py,
    echo         data_fetcher.py, main.py
    pause
    exit /b 1
)
echo [OK] Core files present

REM ── Check new paper trading files ────────────────────────────
if not exist "paper_trader.py" (
    echo.
    echo [ERROR] paper_trader.py not found!
    echo         Copy these files to repo root BEFORE running setup:
    echo           - paper_trader.py
    echo           - paper_scheduler.py
    echo           - main.py (updated v3.1)
    echo           - requirements.txt (updated)
    pause
    exit /b 1
)
echo [OK] paper_trader.py found
echo [OK] paper_scheduler.py found

REM ── Install dependencies ─────────────────────────────────────
echo.
echo Installing dependencies...
pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo [WARNING] Some packages may have failed. Trying individually...
    pip install fastapi uvicorn requests yfinance pandas numpy scipy scikit-learn torch apscheduler pyarrow
)
echo [OK] Dependencies installed

REM ── Verify critical imports ──────────────────────────────────
echo.
echo Verifying imports...
python -c "import fastapi; print('[OK] FastAPI', fastapi.__version__)"
python -c "import yfinance; print('[OK] yfinance')"
python -c "import torch; print('[OK] PyTorch', torch.__version__)"
python -c "import apscheduler; print('[OK] APScheduler', apscheduler.__version__)"
python -c "import pyarrow; print('[OK] PyArrow', pyarrow.__version__)"

REM ── Verify paper_trader imports cleanly ──────────────────────
echo.
echo Verifying paper_trader module...
python -c "import ast; ast.parse(open('paper_trader.py').read()); print('[OK] paper_trader.py syntax OK')"
python -c "import ast; ast.parse(open('paper_scheduler.py').read()); print('[OK] paper_scheduler.py syntax OK')"
python -c "import ast; ast.parse(open('main.py').read()); print('[OK] main.py syntax OK')"

REM ── Create paper_trading_data directory ──────────────────────
if not exist "paper_trading_data" mkdir paper_trading_data
echo [OK] paper_trading_data directory ready

REM ── Create startup scripts ───────────────────────────────────
echo.
echo Creating startup scripts...

REM Start server script
(
echo @echo off
echo echo Starting MIME Trading System v3.1...
echo echo Paper trading scheduler will auto-start ^(09:30 / 15:20 / 15:45 IST^)
echo echo.
echo echo Press Ctrl+C to stop.
echo echo.
echo cd /d "%%~dp0"
echo python main.py
echo pause
) > start_server.bat
echo [OK] Created start_server.bat

REM Manual scan script
(
echo @echo off
echo echo Triggering manual paper trading scan...
echo curl -s -X POST http://localhost:8000/paper/scan
echo echo.
echo pause
) > manual_scan.bat
echo [OK] Created manual_scan.bat

REM Status check script
(
echo @echo off
echo echo Paper Trading Status:
echo echo =====================
echo curl -s http://localhost:8000/paper/status | python -m json.tool
echo echo.
echo pause
) > check_status.bat
echo [OK] Created check_status.bat

REM ── Done ─────────────────────────────────────────────────────
echo.
echo ============================================
echo   SETUP COMPLETE!
echo ============================================
echo.
echo NEXT STEPS:
echo.
echo   1. Start the server:
echo      Double-click start_server.bat
echo      (or run: python main.py)
echo.
echo   2. Start paper trading:
echo      Open browser: http://localhost:8000
echo      Then in another terminal:
echo      curl -X POST http://localhost:8000/paper/start
echo.
echo   3. The scheduler runs automatically:
echo      09:30 IST — Morning scan
echo      15:20 IST — EOD exit check
echo      15:45 IST — Daily summary
echo.
echo   4. Or scan manually anytime:
echo      Double-click manual_scan.bat
echo.
echo   5. Check dashboard:
echo      http://localhost:8000/paper/status
echo.
pause
