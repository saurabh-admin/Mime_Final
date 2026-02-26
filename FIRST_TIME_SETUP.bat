@echo off
title MIME V8 — First Time Setup
echo.
echo ============================================
echo   MIME V8 — FIRST TIME SETUP
echo   This will install all dependencies.
echo ============================================
echo.

cd /d "%~dp0"

echo Step 1: Creating virtual environment...
python -m venv mime_env
call mime_env\Scripts\activate

echo.
echo Step 2: Upgrading pip...
python -m pip install --upgrade pip

echo.
echo Step 3: Installing PyTorch (CPU)...
pip install torch --index-url https://download.pytorch.org/whl/cpu

echo.
echo Step 4: Installing other dependencies...
pip install "numpy<2.0" pandas scipy scikit-learn yfinance hmmlearn
pip install fastapi "uvicorn[standard]" requests "apscheduler>=3.10" pyarrow aiohttp python-dotenv pydantic

echo.
echo Step 5: Verifying installation...
python -c "import torch; import numpy; import pandas; import yfinance; print('All good! Torch:', torch.__version__, '| NumPy:', numpy.__version__)"

echo.
echo Step 6: Initial training (this takes 10-20 minutes)...
python train_v3.py

echo.
echo ============================================
echo   Setup complete!
echo   
echo   Daily:   Double-click RUN_DAILY.bat
echo   Weekly:  Double-click RUN_WEEKLY_RETRAIN.bat
echo   Check:   Double-click RUN_HEALTH_CHECK.bat
echo ============================================
echo.
pause
