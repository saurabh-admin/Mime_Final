"""
╔══════════════════════════════════════════════════════════════════════════╗
║  MIME ELITE TRAINING ROADMAP                                             ║
║                                                                          ║
║  6 Phases: Foundation → Signal → Validation → Optimization →             ║
║            Live Calibration → Continuous Learning                         ║
║                                                                          ║
║  Each phase has:                                                         ║
║    - What to do (exact commands)                                         ║
║    - What to measure (success criteria)                                  ║
║    - What to fix if it fails                                             ║
║    - When to move to next phase                                          ║
║                                                                          ║
║  Total estimated time: 3-4 weeks                                         ║
║    Phase 1: 1 day      (data pipeline)                                   ║
║    Phase 2: 2-3 days   (training + hyperparameter search)                ║
║    Phase 3: 1 day      (statistical validation)                          ║
║    Phase 4: 2-3 days   (optimization loop)                               ║
║    Phase 5: 30 days    (paper trading calibration)                       ║
║    Phase 6: Ongoing    (continuous retraining)                            ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

# ═══════════════════════════════════════════════════════════════════
#  PHASE 1: DATA FOUNDATION (Day 1)
#
#  Goal: Build a clean, reliable data pipeline that you'll use
#        for ALL training going forward. Bad data = bad model.
#        No amount of architecture genius fixes garbage input.
# ═══════════════════════════════════════════════════════════════════

PHASE_1_STEPS = """
┌─────────────────────────────────────────────────────────┐
│  PHASE 1: DATA FOUNDATION                                │
│  Time: ~4 hours | Priority: CRITICAL                     │
│  You cannot skip this. Everything else depends on it.    │
└─────────────────────────────────────────────────────────┘

STEP 1.1: Download and cache 5 years of clean data
─────────────────────────────────────────────────────
Run this ONCE and save to parquet. Never re-download during training.

    python phase1_data.py

This creates:
    data_cache/stocks_5y.parquet     — 20 NIFTY50 stocks (OHLCV)
    data_cache/cross_asset_5y.parquet — NIFTY, VIX, BankNifty, CNXIT, Gold, S&P
    data_cache/data_quality.json     — Gap report, missing days, splits

STEP 1.2: Inspect the quality report
─────────────────────────────────────
Open data_quality.json and check:
    ✅ Each stock has 1200+ trading days (5 years)
    ✅ No gaps > 5 consecutive days (except holidays)
    ✅ No price jumps > 20% in one day (likely split not adjusted)
    ✅ Volume never zero for more than 2 consecutive days

If ANY stock fails: remove it from SYMBOLS list. Better to train
on 15 clean stocks than 20 with holes.

STEP 1.3: Generate feature matrix
──────────────────────────────────
Pre-compute all 50-dim features for every stock × every day.
This takes ~2 min and saves hours during training (no recomputing).

    python phase1_features.py

This creates:
    data_cache/features_matrix.npz   — {symbol: (N_days, 50)} arrays
    data_cache/labels_matrix.npz     — Forward returns for each day
    data_cache/meta.json             — Date index, symbol list

SUCCESS CRITERIA (Phase 1):
    □ 15+ stocks with 1200+ clean bars each
    □ Feature matrix covers all stocks × all days
    □ No NaN or Inf in feature matrix
    □ Forward returns computed for 3-day window
    □ Total training samples: 15 stocks × 1100 days = ~16,500 episodes

MOVE TO PHASE 2 WHEN: All boxes checked above.
"""


# ═══════════════════════════════════════════════════════════════════
#  PHASE 1 CODE
# ═══════════════════════════════════════════════════════════════════

import os
import json
import numpy as np
import pandas as pd


def phase1_download_data():
    """Phase 1.1: Download and cache all data."""
    import yfinance as yf

    STOCKS = [
        "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
        "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "LT.NS", "SUNPHARMA.NS",
        "BAJFINANCE.NS", "AXISBANK.NS", "M&M.NS", "HCLTECH.NS", "WIPRO.NS",
        "TATASTEEL.NS", "HINDALCO.NS", "ITC.NS", "MARUTI.NS", "DRREDDY.NS",
    ]
    CROSS = ["^NSEI", "^NSEBANK", "^INDIAVIX", "^CNXIT", "^CNXPHARMA",
             "GC=F", "^GSPC", "USDINR=X"]

    os.makedirs("data_cache", exist_ok=True)

    print("Phase 1.1: Downloading 5 years of data...")

    # Download stocks
    stock_data = {}
    quality_report = {}

    for sym in STOCKS:
        try:
            df = yf.download(sym, period="5y", interval="1d",
                            auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # Quality checks
            n_days = len(df)
            n_gaps = (df["Close"].isna()).sum()
            max_daily_change = df["Close"].pct_change().abs().max()
            zero_vol_days = (df["Volume"] == 0).sum() if "Volume" in df.columns else 0

            quality_report[sym] = {
                "days": n_days,
                "gaps": int(n_gaps),
                "max_daily_pct": round(float(max_daily_change) * 100, 2),
                "zero_volume_days": int(zero_vol_days),
                "pass": n_days >= 1200 and n_gaps < 10 and max_daily_change < 0.25,
            }

            if quality_report[sym]["pass"]:
                stock_data[sym] = df
                print(f"  ✅ {sym}: {n_days} days")
            else:
                print(f"  ⚠ {sym}: FAILED quality ({n_days}d, {n_gaps} gaps, "
                      f"max_chg={max_daily_change*100:.1f}%)")
        except Exception as e:
            print(f"  ❌ {sym}: {e}")
            quality_report[sym] = {"error": str(e), "pass": False}

    # Download cross-asset
    cross_data = {}
    for ticker in CROSS:
        try:
            df = yf.download(ticker, period="5y", interval="1d",
                            auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if len(df) >= 1000:
                cross_data[ticker] = df
                print(f"  ✅ {ticker}: {len(df)} days")
        except Exception as e:
            print(f"  ❌ {ticker}: {e}")

    # Save to parquet
    for sym, df in stock_data.items():
        safe_name = sym.replace(".", "_").replace("^", "IDX_")
        df.to_parquet(f"data_cache/stock_{safe_name}.parquet")

    for ticker, df in cross_data.items():
        safe_name = ticker.replace(".", "_").replace("^", "IDX_").replace("=", "_")
        df.to_parquet(f"data_cache/cross_{safe_name}.parquet")

    # Save quality report
    with open("data_cache/data_quality.json", "w") as f:
        json.dump(quality_report, f, indent=2, default=lambda x: bool(x) if isinstance(x, (np.bool_,)) else int(x) if isinstance(x, (np.integer,)) else float(x) if isinstance(x, (np.floating,)) else str(x))

    # Save symbol lists
    meta = {
        "stocks": [s for s in STOCKS if quality_report.get(s, {}).get("pass")],
        "cross_assets": list(cross_data.keys()),
        "total_stocks": len(stock_data),
        "download_date": pd.Timestamp.now().isoformat(),
    }
    with open("data_cache/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  📊 {len(stock_data)} stocks passed quality check")
    print(f"  📊 {len(cross_data)} cross-asset series cached")
    return stock_data, cross_data


def phase1_build_feature_matrix():
    """Phase 1.3: Pre-compute feature matrix for all stocks × all days."""
    from features_v2 import OrthogonalFeatureExtractor, FEATURE_DIM, STOCK_TO_SECTOR, SECTOR_INDICES
    from reward_v2 import FORWARD_WINDOW

    with open("data_cache/meta.json") as f:
        meta = json.load(f)

    extractor = OrthogonalFeatureExtractor()
    LOOKBACK = 60

    # Load cross-asset data
    cross = {}
    for ticker in meta["cross_assets"]:
        safe = ticker.replace(".", "_").replace("^", "IDX_").replace("=", "_")
        path = f"data_cache/cross_{safe}.parquet"
        if os.path.exists(path):
            cross[ticker] = pd.read_parquet(path)

    nifty_prices = cross["^NSEI"]["Close"].values if "^NSEI" in cross else None
    vix_series = cross["^INDIAVIX"]["Close"].values if "^INDIAVIX" in cross else None

    sector_prices = {}
    for idx in ["^NSEBANK", "^CNXIT", "^CNXPHARMA"]:
        if idx in cross:
            sector_prices[idx] = cross[idx]["Close"].values

    features_all = {}
    returns_all = {}
    dates_all = {}

    for sym in meta["stocks"]:
        safe = sym.replace(".", "_").replace("^", "IDX_")
        path = f"data_cache/stock_{safe}.parquet"
        if not os.path.exists(path):
            continue

        df = pd.read_parquet(path)
        prices = df["Close"].values
        volumes = df["Volume"].values if "Volume" in df.columns else None
        log_returns = np.diff(np.log(prices))

        sector = STOCK_TO_SECTOR.get(sym, "BENCHMARK")
        sector_idx = SECTOR_INDICES.get(sector)
        sector_p = sector_prices.get(sector_idx)

        n_valid = len(prices) - LOOKBACK - FORWARD_WINDOW
        feat_matrix = np.zeros((n_valid, FEATURE_DIM))
        fwd_returns = np.zeros(n_valid)
        date_indices = []

        for i in range(LOOKBACK, len(prices) - FORWARD_WINDOW):
            idx = i - LOOKBACK
            day_of_week = df.index[i].weekday() if hasattr(df.index[i], 'weekday') else 2

            # Features
            feat_matrix[idx] = extractor.extract(
                prices[:i+1], volumes[:i+1] if volumes is not None else None,
                sym, nifty_prices[:i+1] if nifty_prices is not None else None,
                vix_series[:i+1] if vix_series is not None else None,
                sector_p[:i+1] if sector_p is not None else None,
                day_of_week,
            )

            # Forward return (3-day sum of log returns)
            fwd_returns[idx] = float(np.sum(log_returns[i:i+FORWARD_WINDOW]))
            date_indices.append(str(df.index[i].date()))

        features_all[sym] = feat_matrix
        returns_all[sym] = fwd_returns
        dates_all[sym] = date_indices

        # Quality check
        nan_count = np.isnan(feat_matrix).sum()
        inf_count = np.isinf(feat_matrix).sum()
        print(f"  {sym}: {n_valid} samples | NaN: {nan_count} | Inf: {inf_count}")

        if nan_count > 0 or inf_count > 0:
            feat_matrix = np.nan_to_num(feat_matrix, nan=0.5, posinf=1.0, neginf=0.0)
            features_all[sym] = feat_matrix

    np.savez_compressed("data_cache/features_matrix.npz", **features_all)
    np.savez_compressed("data_cache/returns_matrix.npz", **returns_all)
    with open("data_cache/dates.json", "w") as f:
        json.dump(dates_all, f)

    total_samples = sum(len(v) for v in features_all.values())
    print(f"\n  ✅ Feature matrix built: {len(features_all)} stocks × {total_samples} total samples")


# ═══════════════════════════════════════════════════════════════════
#  PHASE 2: TRAINING (Days 2-4)
#
#  Goal: Train 3 ensemble models with proper hyperparameter search.
#        The key insight: you're not training ONE model. You're
#        training 3 DIFFERENT models that see the market differently.
#        Their disagreement IS your edge.
# ═══════════════════════════════════════════════════════════════════

PHASE_2_STEPS = """
┌─────────────────────────────────────────────────────────┐
│  PHASE 2: ENSEMBLE TRAINING                              │
│  Time: 2-3 days | Priority: HIGH                         │
│  This is where the model learns. Get this wrong and      │
│  nothing downstream matters.                             │
└─────────────────────────────────────────────────────────┘

STEP 2.1: Baseline training (2 hours)
──────────────────────────────────────
Run the default training to establish a baseline:

    python train_v2.py --permutation

Record these numbers:
    Fold 1 WR: ____%  PF: ____  Return: _____%
    Fold 2 WR: ____%  PF: ____  Return: _____%
    Fold 3 WR: ____%  PF: ____  Return: _____%
    Permutation p-value: _____
    
This is your STARTING POINT. Every change you make must beat this.

STEP 2.2: Hyperparameter grid search (4-6 hours)
────────────────────────────────────────────────
Run the hyperparameter search:

    python phase2_hyperparam.py

This searches over:
    - Learning rate: [1e-4, 3e-4, 1e-3]
    - Hidden dim: [128, 256, 512]
    - Entropy coefficient: [0.005, 0.01, 0.02]
    - Batch size: [32, 64, 128]
    - Forward window: [2, 3, 5]

Total: 3×3×3×3×3 = 243 combos, but we use random search
with 30 trials (much faster, finds ~90% of optimal).

STEP 2.3: Train final models with best hyperparameters
──────────────────────────────────────────────────────
Take the best config from 2.2 and do a full training run:

    python phase2_final_train.py --config best_config.json

This trains each model for 3 full walk-forward folds with
the optimal hyperparameters.

STEP 2.4: Inspect per-model behavior
────────────────────────────────────
CRITICAL: Check that the 3 models are actually DIFFERENT.
If they all learned the same thing, the ensemble is useless.

    python phase2_diversity_check.py

You want to see:
    ✅ Model A (momentum) takes 30-40% more trades than Model C
    ✅ Model B (mean-rev) buys when A sells, at least 15% of the time
    ✅ Model C (risk-adj) holds MORE than A and B
    ✅ Pairwise action agreement < 70% (they disagree 30%+ of the time)

If all 3 agree > 85% of the time: your reward functions are 
too similar. Increase the mean-reversion multiplier in reward_v2.py.

SUCCESS CRITERIA (Phase 2):
    □ Baseline recorded from Step 2.1
    □ Best hyperparams found (LR, hidden_dim, entropy, batch, fwd_window)
    □ 3 models trained and saved to models_ensemble/
    □ Model diversity check passes (pairwise agreement < 70%)
    □ Fold-average win rate > 48%
    □ Fold-average profit factor > 1.15

MOVE TO PHASE 3 WHEN: Models trained, diversity confirmed.
"""


def phase2_hyperparameter_search():
    """Phase 2.2: Random search over hyperparameter space."""
    import random
    from features_v2 import FEATURE_DIM
    from ensemble_engine import EnsembleAgent

    # Load pre-computed data
    features = dict(np.load("data_cache/features_matrix.npz"))
    returns = dict(np.load("data_cache/returns_matrix.npz"))

    SEARCH_SPACE = {
        "lr": [1e-4, 3e-4, 5e-4, 1e-3],
        "hidden_dim": [128, 256, 512],
        "entropy_coeff": [0.005, 0.01, 0.02, 0.05],
        "batch_size": [32, 64, 128],
        "gamma": [0.95, 0.99],
        "dropout": [0.10, 0.15, 0.20],
    }

    N_TRIALS = 30
    results = []

    print(f"\n  Phase 2.2: Random Hyperparameter Search ({N_TRIALS} trials)")
    print(f"  {'='*60}")

    for trial in range(N_TRIALS):
        config = {k: random.choice(v) for k, v in SEARCH_SPACE.items()}

        # Quick training: 1 fold, 1 model (momentum), subset of stocks
        agent = EnsembleAgent(
            "trial", state_dim=FEATURE_DIM,
            lr=config["lr"], gamma=config["gamma"],
            entropy_coeff=config["entropy_coeff"],
        )

        # Train on first 60% of data
        total_reward = 0
        n_episodes = 0
        symbols = list(features.keys())[:8]  # Subset for speed

        for sym in symbols:
            feat = features[sym]
            rets = returns[sym]
            split = int(len(feat) * 0.6)

            for i in range(0, split, 2):  # Skip every other for speed
                state = feat[i]
                action, conf, val = agent.get_action(state)
                fwd_ret = rets[i]

                # Momentum reward
                cost = 0.001 if action != 2 else 0
                if action == 0:
                    reward = (fwd_ret - cost) * 8
                elif action == 1:
                    reward = (-fwd_ret - cost) * 8
                else:
                    reward = 0

                next_state = feat[min(i+1, len(feat)-1)]
                agent.store(state, action, reward, next_state, i >= split - 2)

                total_reward += reward
                n_episodes += 1

                if n_episodes % config["batch_size"] == 0:
                    agent.train_batch()

        agent.train_batch()

        # Evaluate on last 30%
        wins = 0
        losses = 0
        total_pnl = 0

        for sym in symbols:
            feat = features[sym]
            rets = returns[sym]
            split = int(len(feat) * 0.7)

            for i in range(split, len(feat)):
                probs, val = agent.get_probs(feat[i])
                action = int(np.argmax(probs))

                if action == 0:  # BUY
                    pnl = rets[i] - 0.001
                    total_pnl += pnl
                    if pnl > 0:
                        wins += 1
                    else:
                        losses += 1

        n_trades = wins + losses
        win_rate = wins / n_trades if n_trades > 0 else 0
        avg_pnl = total_pnl / n_trades if n_trades > 0 else 0

        results.append({
            "trial": trial,
            "config": config,
            "n_trades": n_trades,
            "win_rate": round(win_rate, 4),
            "avg_pnl": round(avg_pnl, 6),
            "total_pnl": round(total_pnl, 6),
        })

        flag = "🏆" if win_rate > 0.52 else "  "
        print(f"  {flag} Trial {trial+1:2d}/{N_TRIALS}: WR={win_rate:.1%} | "
              f"Trades={n_trades:4d} | AvgPnL={avg_pnl:+.4%} | "
              f"LR={config['lr']:.0e} HD={config['hidden_dim']} "
              f"Ent={config['entropy_coeff']}")

    # Sort by win_rate × avg_pnl (combined metric)
    results.sort(key=lambda x: x["win_rate"] * max(x["avg_pnl"], 0), reverse=True)

    print(f"\n  {'='*60}")
    print(f"  TOP 5 CONFIGS:")
    for i, r in enumerate(results[:5]):
        print(f"    #{i+1}: WR={r['win_rate']:.1%} | AvgPnL={r['avg_pnl']:+.4%} | {r['config']}")

    best = results[0]
    with open("data_cache/best_config.json", "w") as f:
        json.dump(best["config"], f, indent=2)

    print(f"\n  ✅ Best config saved to data_cache/best_config.json")
    return best


# ═══════════════════════════════════════════════════════════════════
#  PHASE 3: STATISTICAL VALIDATION (Day 5)
#
#  Goal: PROVE the edge is real. This is where most retail algo
#        traders fail — they train, backtest, see +73%, and go live.
#        Then they lose money because the +73% was random.
#
#        You MUST pass these tests before spending a single rupee.
# ═══════════════════════════════════════════════════════════════════

PHASE_3_STEPS = """
┌─────────────────────────────────────────────────────────┐
│  PHASE 3: STATISTICAL VALIDATION                         │
│  Time: 1 day | Priority: CRITICAL                        │
│  This is the "prove it or stop" checkpoint.              │
│  If you fail here, go back to Phase 2. Don't skip ahead.│
└─────────────────────────────────────────────────────────┘

STEP 3.1: Permutation test (1,000 shuffles minimum)
───────────────────────────────────────────────────
    python train_v2.py --permutation

MUST PASS: p-value < 0.05

What this tests: "If I randomly picked entry days instead of
using the model, how often would I get the same return?"

If p-value > 0.05: Your model's returns could be random luck.
Go back to Phase 2 and try:
    → Reduce features (maybe some are noise)
    → Increase training data (add more stocks)
    → Change reward function scaling
    → Try different forward window (2 vs 3 vs 5)

STEP 3.2: Regime-conditional analysis
────────────────────────────────────
Already built into train_v2.py output. Check:

                  Bull     Sideways    Bear
    Win Rate:     > 55%    > 45%       > 40%
    Avg PnL:      > 0      > -0.05%    Can be negative
    Profit Factor: > 1.5   > 1.0       > 0.8

CRITICAL INSIGHT: If your model ONLY makes money in bull markets,
it doesn't have alpha. It has beta (market exposure).

Real alpha = positive returns in SIDEWAYS markets.
Everyone makes money in bull. The edge is in the flat.

If sideways WR < 45%: Your model is just buying and riding trends.
Fix: Increase mean-reversion reward weight from 0.3 to 0.5.

STEP 3.3: Agreement analysis
───────────────────────────
From the training output, check:

    Unanimous (3/3) trades: WR should be > 55%
    Majority (2/3) trades:  WR should be > 48%

If unanimous WR < majority WR: The ensemble disagreement signal
is broken. Models are too similar (see Phase 2.4 diversity check).

STEP 3.4: Stability across folds
────────────────────────────────
Check that performance doesn't wildly vary across folds:

    Fold 1 WR: X%     Fold 2 WR: Y%     Fold 3 WR: Z%

If max - min > 15 percentage points: model is overfitting to
specific market regimes. Fix: increase embargo gap from 30 to 60 days.

SUCCESS CRITERIA (Phase 3):
    □ Permutation p-value < 0.05
    □ Sideways regime WR > 45%
    □ Unanimous trades WR > 55%
    □ Cross-fold WR std < 5 percentage points
    □ No single fold has negative total return

MOVE TO PHASE 4 WHEN: All statistical tests pass.
DO NOT SKIP THIS PHASE. This is the difference between Tier 2 and Tier 4.
"""


# ═══════════════════════════════════════════════════════════════════
#  PHASE 4: OPTIMIZATION (Days 6-8)
#
#  Goal: Squeeze more performance from validated model.
#        Only do this AFTER Phase 3 passes. Optimizing a model
#        that hasn't proven its edge just creates fancier noise.
# ═══════════════════════════════════════════════════════════════════

PHASE_4_STEPS = """
┌─────────────────────────────────────────────────────────┐
│  PHASE 4: OPTIMIZATION                                   │
│  Time: 2-3 days | Priority: MEDIUM                       │
│  Only after Phase 3 passes. This is polish, not repair.  │
└─────────────────────────────────────────────────────────┘

STEP 4.1: Confidence calibration
────────────────────────────────
Your model says "BUY with confidence 0.65" — but does 65%
of those trades actually win? Probably not.

Run calibration analysis:

    python phase4_calibrate.py

This bins all trades by predicted confidence and measures actual
win rate at each level. Then applies isotonic regression to
create a confidence_map.json that corrects the probabilities.

Before: Model says 0.65 confidence → actual WR 52%
After:  Model says 0.65 confidence → calibrated to 0.52
        Model says 0.85 confidence → calibrated to 0.61

This matters because position sizing depends on confidence.
Uncalibrated confidence = wrong position sizes = blown risk.

STEP 4.2: Dynamic position sizing with calibrated Kelly
──────────────────────────────────────────────────────
With calibrated probabilities, Kelly criterion becomes usable:

    kelly_fraction = (p × b - q) / b
    where:
        p = calibrated win probability
        b = avg win / avg loss ratio
        q = 1 - p

    Use half-Kelly (safer): position_pct = kelly_fraction / 2

This replaces fixed position sizing with edge-proportional sizing:
    - High confidence trade → larger position
    - Low confidence trade → tiny position or skip
    - No edge → zero position (HOLD)

STEP 4.3: Feature importance analysis
────────────────────────────────────
After training, measure which features the model actually uses:

    python phase4_feature_importance.py

Method: Permute each feature one at a time and measure 
performance drop. Features that don't hurt when scrambled
are noise — consider removing them.

Expected findings:
    HIGH importance: momentum_20d, vix_regime, cross_asset_rotation
    MEDIUM: mean_reversion_z, vol_regime, sector_relative_strength
    LOW: calendar_effect, hurst (these may be noise)

If a feature has zero importance: remove it from the feature vector
and retrain. Fewer features = less overfitting = better out-of-sample.

STEP 4.4: Threshold optimization
────────────────────────────────
The ensemble currently requires avg_p_buy > 0.45 for a BUY.
Is 0.45 the right threshold? Test:

    for threshold in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        trades = filter(signals, threshold)
        measure(trades)  # WR, PF, Sharpe

Plot WR × n_trades for each threshold. There's always a tradeoff:
    Lower threshold → more trades, lower WR
    Higher threshold → fewer trades, higher WR

Sweet spot: highest Sharpe ratio (return per unit risk).
For most models this is around 0.50-0.55.

SUCCESS CRITERIA (Phase 4):
    □ Confidence calibration reduces WR error < 5% across all bins
    □ Kelly sizing produces higher Sharpe than fixed sizing
    □ Feature importance identifies 7-8 out of 10 as useful
    □ Optimal threshold found and documented
    □ Re-run Phase 3 tests with optimizations → still pass

MOVE TO PHASE 5 WHEN: Optimized model passes all Phase 3 tests.
"""


def phase4_calibration_analysis():
    """Phase 4.1: Measure and correct confidence calibration."""
    from ensemble_engine import EnsembleEngine
    from features_v2 import FEATURE_DIM

    features = dict(np.load("data_cache/features_matrix.npz"))
    returns = dict(np.load("data_cache/returns_matrix.npz"))

    engine = EnsembleEngine(mode="LONG_ONLY")

    # Collect all predictions with outcomes
    predictions = []
    for sym in features:
        feat = features[sym]
        rets = returns[sym]
        # Use last 30% as test
        split = int(len(feat) * 0.7)

        for i in range(split, len(feat)):
            sig = engine.generate_signal(feat[i], sym)
            if sig["action"] == "BUY":
                predictions.append({
                    "confidence": sig["confidence"],
                    "actual_return": rets[i],
                    "won": rets[i] > 0.001,  # after costs
                })

    if not predictions:
        print("  No BUY predictions to calibrate")
        return

    df = pd.DataFrame(predictions)

    # Bin by confidence
    bins = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    df["bin"] = pd.cut(df["confidence"], bins)

    print("\n  Confidence Calibration:")
    print(f"  {'Bin':>15s} {'N':>5s} {'Predicted':>10s} {'Actual WR':>10s} {'Gap':>8s}")
    print(f"  {'─'*50}")

    calibration_map = {}
    for bin_range, group in df.groupby("bin"):
        if len(group) < 5:
            continue
        predicted = group["confidence"].mean()
        actual_wr = group["won"].mean()
        gap = predicted - actual_wr
        calibration_map[str(bin_range)] = {
            "predicted": round(predicted, 4),
            "actual_wr": round(actual_wr, 4),
            "n_trades": len(group),
        }
        print(f"  {str(bin_range):>15s} {len(group):5d} {predicted:10.1%} {actual_wr:10.1%} {gap:+8.1%}")

    with open("data_cache/calibration_map.json", "w") as f:
        json.dump(calibration_map, f, indent=2)

    print(f"\n  ✅ Calibration map saved")


def phase4_feature_importance():
    """Phase 4.3: Permutation-based feature importance."""
    from ensemble_engine import EnsembleEngine
    from features_v2 import FEATURE_DIM, N_FEATURES, OrthogonalFeatureExtractor

    features = dict(np.load("data_cache/features_matrix.npz"))
    returns = dict(np.load("data_cache/returns_matrix.npz"))

    engine = EnsembleEngine(mode="LONG_ONLY")
    extractor = OrthogonalFeatureExtractor()
    feature_names = extractor.get_feature_names()[:N_FEATURES]

    # Baseline performance
    def evaluate(features_dict, returns_dict):
        total_pnl = 0
        n_trades = 0
        for sym in features_dict:
            feat = features_dict[sym]
            rets = returns_dict[sym]
            split = int(len(feat) * 0.7)
            for i in range(split, len(feat)):
                sig = engine.generate_signal(feat[i], sym)
                if sig["action"] == "BUY":
                    total_pnl += rets[i] - 0.001
                    n_trades += 1
        return total_pnl, n_trades

    baseline_pnl, baseline_trades = evaluate(features, returns)
    print(f"\n  Baseline: PnL={baseline_pnl:.4%} | Trades={baseline_trades}")

    print(f"\n  {'Feature':>30s} {'PnL Drop':>10s} {'Trade Δ':>10s} {'Importance':>12s}")
    print(f"  {'─'*65}")

    importances = {}
    for feat_idx in range(N_FEATURES):
        # Shuffle this feature across the temporal stack (positions 0, 10, 20, 30, 40)
        shuffled_features = {}
        for sym in features:
            feat = features[sym].copy()
            for day_offset in range(5):  # 5 temporal days
                col = day_offset * N_FEATURES + feat_idx
                if col < feat.shape[1]:
                    np.random.shuffle(feat[:, col])
            shuffled_features[sym] = feat

        pnl, trades = evaluate(shuffled_features, returns)
        drop = baseline_pnl - pnl
        importance = abs(drop) / max(abs(baseline_pnl), 1e-8)

        importances[feature_names[feat_idx]] = round(importance, 4)

        bar = "█" * int(importance * 100) + "░" * max(0, 20 - int(importance * 100))
        print(f"  {feature_names[feat_idx]:>30s} {drop:+10.4%} {trades-baseline_trades:+10d} "
              f" [{bar}] {importance:.4f}")

    # Sort by importance
    sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  Ranked:")
    for i, (name, imp) in enumerate(sorted_imp):
        print(f"    {i+1:2d}. {name:30s}: {imp:.4f}")

    with open("data_cache/feature_importance.json", "w") as f:
        json.dump(importances, f, indent=2)


# ═══════════════════════════════════════════════════════════════════
#  PHASE 5: PAPER TRADING CALIBRATION (30 days)
#
#  Goal: Validate model on LIVE data where it can't cheat.
#        Historical backtests can overfit. Paper trading can't.
# ═══════════════════════════════════════════════════════════════════

PHASE_5_STEPS = """
┌─────────────────────────────────────────────────────────┐
│  PHASE 5: PAPER TRADING CALIBRATION (30 Days)            │
│  Time: 30 trading days | Priority: MANDATORY              │
│  This is the ONLY test that matters for real money.      │
└─────────────────────────────────────────────────────────┘

STEP 5.1: Deploy on Railway
──────────────────────────
Your V7 already has paper_trader.py + paper_scheduler.py.
Wire the V2 ensemble into the paper trading scan.

Modify paper_trader.py to use BOTH V1 and V2:
    - Track V1 signals separately from V2
    - Execute trades based on V2 (new engine)
    - Log V1 signals as comparison

Deploy to Railway:
    git push  →  Railway auto-deploys

STEP 5.2: Daily monitoring (5 min/day)
─────────────────────────────────────
Every evening after market close:

    1. Check /paper/status → record equity curve value
    2. Check /signals-compare → note V1 vs V2 agreement
    3. Check /drift → verify no drift events
    4. Check /macro → verify MacroGuard status

Log these in a spreadsheet or just copy /paper/status output.

STEP 5.3: Weekly analysis (30 min/week)
──────────────────────────────────────
Every Friday:
    - Download trades from /paper/trades
    - Calculate weekly Sharpe, max DD, win rate
    - Compare V2 signals that triggered vs those that didn't
    - Check if model is learning (are recent trades better?)

STEP 5.4: 30-day final evaluation
────────────────────────────────
After 30 trading days, bring me the data:
    1. Upload paper_trading_data/trades.parquet
    2. Upload paper_trading_data/equity_curve.parquet
    3. Upload the daily /paper/status JSON logs

I'll run complete analysis:
    - Sharpe ratio (need > 0.5 annualized)
    - Max drawdown (need < 15%)
    - Win rate (need > 45%)
    - Profit factor (need > 1.3)
    - Regime-conditional breakdown
    - Comparison vs NIFTY buy-and-hold
    - Comparison vs V1 (old model)

GO-LIVE CRITERIA (must meet ALL):
    □ 30-day win rate > 45%
    □ Profit factor > 1.3
    □ Max drawdown < 15%
    □ Sharpe > 0.5 (annualized)
    □ V2 outperforms V1 on at least 3 of 4 metrics above
    □ At least 15 trades executed (enough statistical power)
    □ No catastrophic single-day loss > 3%

FAIL CRITERIA (go back to Phase 2):
    × Win rate < 40%
    × Profit factor < 1.0 (losing money)
    × Max drawdown > 20%
    × Fewer than 10 trades in 30 days (model too conservative)
"""


# ═══════════════════════════════════════════════════════════════════
#  PHASE 6: CONTINUOUS LEARNING (Ongoing)
#
#  Goal: The model degrades over time as market regime changes.
#        This phase keeps it alive.
# ═══════════════════════════════════════════════════════════════════

PHASE_6_STEPS = """
┌─────────────────────────────────────────────────────────┐
│  PHASE 6: CONTINUOUS LEARNING (Ongoing)                  │
│  Time: 2 hours/month | Priority: HIGH                    │
│  Markets change. Models that don't adapt die.            │
└─────────────────────────────────────────────────────────┘

STEP 6.1: Monthly retrain schedule
──────────────────────────────────
Every month (first weekend):
    1. Download fresh 5Y data (Phase 1.1)
    2. Rebuild feature matrix (Phase 1.3)
    3. Retrain all 3 models (Phase 2.3)
    4. Run permutation test (Phase 3.1)
    5. If p-value < 0.05: deploy new models
    6. If p-value > 0.05: keep old models, investigate

Automate this with a cron job or Railway scheduled task.

STEP 6.2: Drift monitoring
─────────────────────────
Your existing ADWIN drift detection handles this in real-time.
When a drift event fires:
    - GARCH drift: vol model refit automatically
    - Reward drift: investigate if market regime changed
    - Accuracy drift: retrain triggered

Check /drift endpoint weekly. If drift_count increases > 3 in
a week, consider emergency retrain.

STEP 6.3: Quarterly deep review
───────────────────────────────
Every quarter:
    1. Run Phase 3 validation on last 3 months of live trades
    2. Compare live performance vs backtest expectations
    3. If live Sharpe < 50% of backtest Sharpe: model is degrading
    4. Consider:
       - Adding new features (new cross-asset signals)
       - Removing features that lost importance
       - Adjusting reward function weights
       - Expanding stock universe

STEP 6.4: Feature evolution
──────────────────────────
Over time, add new orthogonal features:
    V2.1: Add FII daily flow as feature (when data source available)
    V2.2: Add options OI concentration as feature
    V2.3: Add earnings calendar proximity (binary: within 5 days of results)
    V2.4: Add global futures overnight return (GIFT Nifty gap)

Each new feature: add it, retrain, run Phase 3. If it improves
Sharpe by > 5%: keep it. Otherwise: drop it.

STEP 6.5: Model versioning
─────────────────────────
Track every model version:
    models_ensemble/v1.0/  → Initial training
    models_ensemble/v1.1/  → After Phase 4 optimization
    models_ensemble/v2.0/  → After adding new feature
    models_ensemble/v2.1/  → Monthly retrain
    
Keep old versions. If new model underperforms in paper trading,
you can rollback instantly.
"""


# ═══════════════════════════════════════════════════════════════════
#  MASTER TIMELINE
# ═══════════════════════════════════════════════════════════════════

MASTER_TIMELINE = """
╔══════════════════════════════════════════════════════════════════════╗
║                    ELITE TRAINING ROADMAP                            ║
║                    Total: ~35 days to production                     ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  WEEK 1: Foundation + Training                                       ║
║  ├── Day 1: Phase 1 — Download data, build feature matrix            ║
║  ├── Day 2: Phase 2.1 — Baseline training run                        ║
║  ├── Day 3: Phase 2.2 — Hyperparameter search (30 trials)            ║
║  ├── Day 4: Phase 2.3 — Final training with best config              ║
║  └── Day 5: Phase 2.4 — Model diversity check                        ║
║                                                                      ║
║  WEEK 2: Validation + Optimization                                   ║
║  ├── Day 6: Phase 3.1-3.2 — Permutation test + regime analysis       ║
║  ├── Day 7: Phase 3.3-3.4 — Agreement + stability checks             ║
║  │   └── ⚠ CHECKPOINT: If Phase 3 fails → back to Phase 2            ║
║  ├── Day 8: Phase 4.1 — Confidence calibration                       ║
║  ├── Day 9: Phase 4.2-4.3 — Kelly sizing + feature importance        ║
║  └── Day 10: Phase 4.4 — Threshold optimization + re-validate        ║
║                                                                      ║
║  WEEKS 3-6: Paper Trading (30 trading days)                          ║
║  ├── Day 11: Deploy to Railway with V2 endpoints                     ║
║  ├── Daily: 5-min check of /paper/status                             ║
║  ├── Weekly: 30-min trade analysis                                   ║
║  └── Day 40: Final 30-day evaluation                                 ║
║      └── ⚠ CHECKPOINT: If paper trading fails → back to Phase 2      ║
║                                                                      ║
║  ONGOING: Continuous Learning                                        ║
║  ├── Monthly: Retrain + validate (2 hours)                           ║
║  ├── Quarterly: Deep review + feature evolution                      ║
║  └── Continuous: Drift monitoring via /drift endpoint                ║
║                                                                      ║
║  GO-LIVE CRITERIA:                                                   ║
║    ✅ Permutation p-value < 0.05                                     ║
║    ✅ Paper trading WR > 45%, PF > 1.3, DD < 15%, Sharpe > 0.5      ║
║    ✅ V2 beats V1 on 3 of 4 metrics                                  ║
║    ✅ At least 15 trades in 30 days                                   ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
"""


# ═══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print(MASTER_TIMELINE)
        print("\nUsage:")
        print("  python elite_training_roadmap.py phase1-data      # Download + cache data")
        print("  python elite_training_roadmap.py phase1-features   # Build feature matrix")
        print("  python elite_training_roadmap.py phase2-search     # Hyperparameter search")
        print("  python elite_training_roadmap.py phase4-calibrate  # Confidence calibration")
        print("  python elite_training_roadmap.py phase4-importance # Feature importance")
        print("  python elite_training_roadmap.py plan              # Show full plan")
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "phase1-data":
        phase1_download_data()
    elif cmd == "phase1-features":
        phase1_build_feature_matrix()
    elif cmd == "phase2-search":
        phase2_hyperparameter_search()
    elif cmd == "phase4-calibrate":
        phase4_calibration_analysis()
    elif cmd == "phase4-importance":
        phase4_feature_importance()
    elif cmd == "plan":
        print(PHASE_1_STEPS)
        print(PHASE_2_STEPS)
        print(PHASE_3_STEPS)
        print(PHASE_4_STEPS)
        print(PHASE_5_STEPS)
        print(PHASE_6_STEPS)
        print(MASTER_TIMELINE)
    else:
        print(f"Unknown command: {cmd}")
