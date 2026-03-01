"""
╔══════════════════════════════════════════════════════════════════════╗
║  TRAIN GATE 13 — Walk-Forward Training Pipeline                     ║
║                                                                      ║
║  Usage:                                                              ║
║    python train_gate13.py                      # Train both models  ║
║    python train_gate13.py --tft-only           # TFT only           ║
║    python train_gate13.py --attn-only          # Attention only     ║
║    python train_gate13.py --epochs 100         # Custom epochs      ║
║                                                                      ║
║  Requirements:                                                       ║
║    pip install torch yfinance pandas numpy                          ║
║                                                                      ║
║  Output:                                                             ║
║    models/gate13/tft_model.pt                                       ║
║    models/gate13/cross_attn_model.pt                                ║
║    models/gate13/training_report.json                               ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

# Add parent dir to path for MIME imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gate13_tft_attention import (
    GLOBAL_ASSETS,
    HORIZONS,
    N_FEATURES_PER_DAY,
    SECTORS,
    SECTOR_TO_IDX,
    Gate13Trainer,
    prepare_global_asset_features,
    prepare_known_future_inputs,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("TRAIN_GATE13")

# ═══════════════════════════════════════════════════════════════════════
#  STOCK UNIVERSE & SECTOR MAP (from macro_guard.py)
# ═══════════════════════════════════════════════════════════════════════

STOCK_SECTOR_MAP = {
    "HDFCBANK.NS": "BANKING", "ICICIBANK.NS": "BANKING", "SBIN.NS": "BANKING",
    "KOTAKBANK.NS": "BANKING", "AXISBANK.NS": "BANKING",
    "BAJFINANCE.NS": "NBFC", "SHRIRAMFIN.NS": "NBFC",
    "HDFCLIFE.NS": "INSURANCE", "SBILIFE.NS": "INSURANCE",
    "INFY.NS": "IT", "TCS.NS": "IT", "HCLTECH.NS": "IT", "WIPRO.NS": "IT",
    "TECHM.NS": "IT", "LTIM.NS": "IT",
    "RELIANCE.NS": "ENERGY", "ONGC.NS": "ENERGY", "BPCL.NS": "ENERGY",
    "NTPC.NS": "POWER", "POWERGRID.NS": "POWER", "COALINDIA.NS": "POWER",
    "SUNPHARMA.NS": "PHARMA", "CIPLA.NS": "PHARMA", "DRREDDY.NS": "PHARMA",
    "DIVISLAB.NS": "PHARMA", "APOLLOHOSP.NS": "PHARMA",
    "TATAMOTORS.NS": "AUTO", "M&M.NS": "AUTO", "MARUTI.NS": "AUTO",
    "BAJAJ-AUTO.NS": "AUTO", "EICHERMOT.NS": "AUTO", "HEROMOTOCO.NS": "AUTO",
    "TATASTEEL.NS": "METALS", "JSWSTEEL.NS": "METALS", "HINDALCO.NS": "METALS",
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG", "BRITANNIA.NS": "FMCG",
    "TATACONSUM.NS": "FMCG",
    "TITAN.NS": "CONSUMER", "ADANIPORTS.NS": "INFRA", "BHARTIARTL.NS": "TELECOM",
}

SECTOR_INDICES = {
    "BANKING": "^NSEBANK",
    "IT": "^CNXIT",
    "PHARMA": "^CNXPHARMA",
    "ENERGY": "^NSEI",  # Use Nifty as proxy
    "AUTO": "^NSEI",
    "METALS": "^NSEI",
    "FMCG": "^NSEI",
}


def fetch_stock_data(symbols: list, period: str = "5y") -> pd.DataFrame:
    """Fetch daily OHLCV for all stocks."""
    logger.info(f"Fetching {len(symbols)} stocks ({period})...")
    data = yf.download(symbols, period=period, progress=False)
    if data.empty:
        logger.error("Failed to fetch stock data")
        return pd.DataFrame()

    col_levels = data.columns.get_level_values(0) if isinstance(data.columns, pd.MultiIndex) else data.columns
    closes = data["Adj Close"] if "Adj Close" in col_levels else data["Close"]
    volumes = data["Volume"] if "Volume" in col_levels else None

    # Flatten MultiIndex columns if present (e.g., ('Close', 'RELIANCE.NS') → 'RELIANCE.NS')
    if isinstance(closes.columns, pd.MultiIndex):
        closes.columns = closes.columns.get_level_values(-1)
    if volumes is not None and isinstance(volumes.columns, pd.MultiIndex):
        volumes.columns = volumes.columns.get_level_values(-1)

    return closes, volumes


def compute_features_v2_simple(
    prices: np.ndarray,
    volumes: np.ndarray = None,
    nifty: np.ndarray = None,
    vix: np.ndarray = None,
    lookback: int = 5,
) -> np.ndarray:
    """
    Simplified feature extraction matching features_v2.py output shape.
    Produces 10 features per day × lookback days = 50-dim vector per timestep.

    This is a standalone version for training. In production, use features_v2.py directly.
    """
    T = len(prices)
    returns = np.diff(np.log(prices + 1e-8), prepend=np.log(prices[0]))

    # 10 base features
    features = np.zeros((T, 10))

    # 1. Momentum 20d
    features[:, 0] = pd.Series(returns).rolling(20).sum().fillna(0).values

    # 2. Mean reversion z-score
    ret_mean = pd.Series(returns).rolling(20).mean().fillna(0).values
    ret_std = pd.Series(returns).rolling(20).std().fillna(1).values
    features[:, 1] = (returns - ret_mean) / (ret_std + 1e-8)

    # 3. Volatility regime
    vol_20 = pd.Series(returns).rolling(20).std().fillna(0).values
    vol_60 = pd.Series(returns).rolling(60).std().fillna(0).values
    features[:, 2] = vol_20 / (vol_60 + 1e-8)

    # 4. Volume confirmation
    if volumes is not None and len(volumes) == T:
        vol_sma = pd.Series(volumes).rolling(20).mean().fillna(1).values
        features[:, 3] = volumes / (vol_sma + 1e-8)
    else:
        features[:, 3] = 1.0

    # 5. Hurst exponent (simplified)
    for i in range(60, T):
        window = returns[i-60:i]
        if np.std(window) > 1e-8:
            lags = range(2, 21)
            taus = []
            for lag in lags:
                tau = np.std(np.subtract(window[lag:], window[:-lag]))
                taus.append(tau)
            taus = np.array(taus)
            taus = taus[taus > 0]
            if len(taus) > 5:
                log_lags = np.log(np.array(list(lags))[:len(taus)])
                log_taus = np.log(taus)
                poly = np.polyfit(log_lags, log_taus, 1)
                features[i, 4] = poly[0]

    # 6. Cross-asset rotation (sector vs nifty)
    if nifty is not None and len(nifty) == T:
        nifty_ret = np.diff(np.log(nifty + 1e-8), prepend=np.log(nifty[0]))
        features[:, 5] = pd.Series(returns - nifty_ret).rolling(20).sum().fillna(0).values

    # 7. VIX regime
    if vix is not None and len(vix) == T:
        features[:, 6] = (vix - pd.Series(vix).rolling(20).mean().fillna(vix[0]).values) / (
            pd.Series(vix).rolling(20).std().fillna(1).values + 1e-8
        )

    # 8. Calendar effect (sin encoding of day-of-year)
    features[:, 7] = 0.0  # Placeholder — filled per date in production

    # 9. Distance from 52-week high
    high_52w = pd.Series(prices).rolling(252, min_periods=20).max().fillna(prices[0]).values
    features[:, 8] = (prices - high_52w) / (high_52w + 1e-8)

    # 10. Sector relative strength (simplified — uses cross-asset as proxy)
    features[:, 9] = features[:, 5]

    # Clip extremes
    features = np.clip(features, -5, 5)

    # Build lookback windows: (T, lookback * 10) = (T, 50)
    result = np.zeros((T, lookback * 10))
    for t in range(lookback, T):
        for d in range(lookback):
            result[t, d * 10:(d + 1) * 10] = features[t - d]

    return result


def train_pipeline(args):
    """Main training pipeline."""

    start_time = time.time()
    model_dir = args.model_dir
    os.makedirs(model_dir, exist_ok=True)

    stocks = list(STOCK_SECTOR_MAP.keys())

    # ════════════════════════════════════════════════════════
    #  PHASE 1: Fetch Data
    # ════════════════════════════════════════════════════════

    logger.info("=" * 60)
    logger.info("PHASE 1: Fetching market data")
    logger.info("=" * 60)

    closes, volumes = fetch_stock_data(stocks, period="5y")
    if closes.empty:
        logger.error("No data fetched. Exiting.")
        return

    # Fetch Nifty 50 and India VIX for features
    _nifty_raw = yf.download("^NSEI", period="5y", progress=False)
    _nc = _nifty_raw.columns.get_level_values(0) if isinstance(_nifty_raw.columns, pd.MultiIndex) else _nifty_raw.columns
    nifty_data = _nifty_raw["Adj Close"] if "Adj Close" in _nc else _nifty_raw["Close"]
    # Flatten if MultiIndex resulted in single-column DataFrame
    if isinstance(nifty_data, pd.DataFrame):
        nifty_data = nifty_data.iloc[:, 0]

    _vix_raw = yf.download("^INDIAVIX", period="5y", progress=False)
    _vc = _vix_raw.columns.get_level_values(0) if isinstance(_vix_raw.columns, pd.MultiIndex) else _vix_raw.columns
    vix_data = _vix_raw["Adj Close"] if "Adj Close" in _vc else _vix_raw["Close"]
    if isinstance(vix_data, pd.DataFrame):
        vix_data = vix_data.iloc[:, 0]

    # Align all data
    common_dates = closes.index
    nifty_aligned = nifty_data.reindex(common_dates).ffill().bfill().values
    vix_aligned = vix_data.reindex(common_dates).ffill().fillna(20).values

    logger.info(f"Data: {len(common_dates)} trading days, {len(stocks)} stocks")

    # ════════════════════════════════════════════════════════
    #  PHASE 2: Feature Engineering
    # ════════════════════════════════════════════════════════

    logger.info("=" * 60)
    logger.info("PHASE 2: Computing features")
    logger.info("=" * 60)

    features_dict = {}
    returns_dict = {}

    for sym in stocks:
        if sym not in closes.columns:
            continue

        px = closes[sym].ffill().values
        vol = volumes[sym].ffill().values if volumes is not None and sym in volumes.columns else None

        if np.isnan(px).sum() > len(px) * 0.3:
            logger.warning(f"  Skipping {sym}: >30% NaN")
            continue

        # Fill remaining NaN
        px = pd.Series(px).ffill().bfill().values
        if vol is not None:
            vol = pd.Series(vol).ffill().bfill().values

        feats = compute_features_v2_simple(px, vol, nifty_aligned, vix_aligned)
        rets = np.diff(np.log(px + 1e-8), prepend=0.0)

        features_dict[sym] = feats
        returns_dict[sym] = rets

    logger.info(f"Features computed for {len(features_dict)} stocks")

    # Known future inputs
    known_inputs = prepare_known_future_inputs(common_dates)

    # ════════════════════════════════════════════════════════
    #  PHASE 3: Train TFT
    # ════════════════════════════════════════════════════════

    trainer = Gate13Trainer(model_dir=model_dir, lr=args.lr)
    report = {"timestamp": datetime.now().isoformat(), "stocks": len(features_dict)}

    if not args.attn_only:
        logger.info("=" * 60)
        logger.info("PHASE 3: Training Temporal Fusion Transformer")
        logger.info("=" * 60)

        tft_metrics = trainer.train_tft(
            features_dict=features_dict,
            returns_dict=returns_dict,
            known_inputs=known_inputs,
            sector_map=STOCK_SECTOR_MAP,
            epochs=args.epochs,
            batch_size=args.batch_size,
            train_days=252,
            test_days=21,
            purge_gap=5,
            patience=args.patience,
        )

        report["tft"] = {
            "final_train_loss": float(tft_metrics["train_loss"][-1]) if tft_metrics["train_loss"] else None,
            "final_val_loss": float(tft_metrics["val_loss"][-1]) if tft_metrics["val_loss"] else None,
            "final_val_acc": float(tft_metrics["val_acc"][-1]) if tft_metrics["val_acc"] else None,
            "n_epochs": len(tft_metrics["train_loss"]),
        }
        logger.info(f"TFT Results: val_acc={report['tft']['final_val_acc']}")

    # ════════════════════════════════════════════════════════
    #  PHASE 4: Train Cross-Asset Attention
    # ════════════════════════════════════════════════════════

    if not args.tft_only:
        logger.info("=" * 60)
        logger.info("PHASE 4: Training Cross-Asset Attention")
        logger.info("=" * 60)

        global_features, regime_context = prepare_global_asset_features(lookback_days=1200)

        if len(global_features) > 0:
            # Build sector return series
            sector_returns = {}
            for sector_name, idx_ticker in SECTOR_INDICES.items():
                try:
                    _idx_raw = yf.download(idx_ticker, period="5y", progress=False)
                    _ic = _idx_raw.columns.get_level_values(0) if isinstance(_idx_raw.columns, pd.MultiIndex) else _idx_raw.columns
                    idx_data = _idx_raw["Adj Close"] if "Adj Close" in _ic else _idx_raw["Close"]
                    if isinstance(idx_data, pd.DataFrame):
                        idx_data = idx_data.iloc[:, 0]
                    idx_rets = np.diff(np.log(idx_data.values + 1e-8), prepend=0.0)
                    # Align to global_features length
                    if len(idx_rets) >= len(global_features):
                        sector_returns[sector_name] = idx_rets[-len(global_features):]
                    else:
                        # Pad with zeros
                        padded = np.zeros(len(global_features))
                        padded[-len(idx_rets):] = idx_rets
                        sector_returns[sector_name] = padded
                except Exception as e:
                    logger.warning(f"  Failed to fetch {sector_name} index: {e}")

            if sector_returns:
                attn_metrics = trainer.train_attention(
                    global_features_series=global_features,
                    sector_returns=sector_returns,
                    regime_series=regime_context,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    patience=args.patience,
                )
                report["attention"] = attn_metrics
            else:
                logger.error("No sector return data — skipping attention training")
        else:
            logger.error("No global features — skipping attention training")

    # ════════════════════════════════════════════════════════
    #  PHASE 5: Save Report
    # ════════════════════════════════════════════════════════

    elapsed = time.time() - start_time
    report["elapsed_seconds"] = round(elapsed, 1)

    report_path = os.path.join(model_dir, "training_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("=" * 60)
    logger.info(f"Training complete in {elapsed:.0f}s")
    logger.info(f"Models saved to {model_dir}/")
    logger.info(f"Report: {report_path}")
    logger.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Gate 13 models")
    parser.add_argument("--model-dir", default="models/gate13", help="Model output directory")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs per fold")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--tft-only", action="store_true", help="Train TFT only")
    parser.add_argument("--attn-only", action="store_true", help="Train attention only")

    args = parser.parse_args()
    train_pipeline(args)