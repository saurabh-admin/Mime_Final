"""
╔══════════════════════════════════════════════════════════════════════╗
║  Train V2 — Ensemble Training with Statistical Validation            ║
║                                                                      ║
║  Key improvements over V7 training:                                  ║
║    1. Purged Walk-Forward Cross-Validation (no data leakage)        ║
║    2. Three models trained with different reward functions            ║
║    3. Permutation test: proves edge is real, not random              ║
║    4. Regime-conditional performance breakdown                       ║
║    5. Transaction costs in reward (model learns trading costs)       ║
║    6. Forward window = 3 days (was 5, now matches features)          ║
║                                                                      ║
║  Usage:                                                              ║
║    python train_v2.py                     # Full training            ║
║    python train_v2.py --permutation       # + permutation test       ║
║    python train_v2.py --regime-analysis   # + regime breakdown       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from typing import Dict, List, Tuple, Optional

from features_v2 import OrthogonalFeatureExtractor, FEATURE_DIM, N_FEATURES
from reward_v2 import (
    reward_momentum, reward_mean_reversion, reward_risk_adjusted,
    FORWARD_WINDOW, TRANSACTION_COST,
)
from ensemble_engine import EnsembleEngine, EnsembleAgent, ACTION_MAP


# ═══════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════

SYMBOLS = [
    "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS",
    "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS", "LT.NS", "SUNPHARMA.NS",
    "TATAMOTORS.NS", "BAJFINANCE.NS", "AXISBANK.NS", "M&M.NS", "HCLTECH.NS",
    "MARUTI.NS", "WIPRO.NS", "TATASTEEL.NS", "HINDALCO.NS", "ITC.NS",
]

CROSS_ASSET_TICKERS = ["^NSEI", "^NSEBANK", "^CNXIT", "^CNXPHARMA", "^INDIAVIX"]

LOOKBACK = 60         # Bars of history for features
BATCH_SIZE = 64       # Train every N episodes
EMBARGO_DAYS = 30     # Gap between train/test to prevent leakage
DATA_PERIOD = "5y"    # Historical data period


# ═══════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════

def load_data() -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Load historical data for all symbols + cross-asset data.
    Returns (stock_data_dict, cross_asset_df).
    """
    print("\n  📥 Downloading market data...")

    all_tickers = SYMBOLS + CROSS_ASSET_TICKERS
    raw = yf.download(all_tickers, period=DATA_PERIOD, interval="1d",
                      progress=True, auto_adjust=True, group_by="ticker")

    stock_data = {}
    for sym in SYMBOLS:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                df = raw[sym].dropna()
            else:
                df = raw.dropna()
            if len(df) >= LOOKBACK + FORWARD_WINDOW + 50:
                stock_data[sym] = df
                print(f"    ✅ {sym}: {len(df)} bars")
            else:
                print(f"    ⚠ {sym}: insufficient data ({len(df)} bars)")
        except Exception as e:
            print(f"    ❌ {sym}: {e}")

    # Cross-asset data
    cross_data = {}
    for ticker in CROSS_ASSET_TICKERS:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                df = raw[ticker]["Close"].dropna()
            else:
                df = raw["Close"].dropna()
            cross_data[ticker] = df
        except Exception:
            pass

    cross_df = pd.DataFrame(cross_data)
    print(f"\n  📊 Loaded {len(stock_data)} stocks, {len(cross_data)} cross-asset series")
    return stock_data, cross_df


# ═══════════════════════════════════════════════════════════════
#  PURGED WALK-FORWARD CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════

def purged_walk_forward_splits(
    n_days: int,
    n_folds: int = 3,
    embargo: int = EMBARGO_DAYS,
    min_train_pct: float = 0.40,
) -> List[Tuple[range, range]]:
    """
    Generate train/test splits with embargo gap.

    Example for 1000 days, 3 folds, 30-day embargo:
        Fold 1: Train [0-399]   | Embargo [400-429] | Test [430-599]
        Fold 2: Train [0-599]   | Embargo [600-629] | Test [630-799]
        Fold 3: Train [0-799]   | Embargo [800-829] | Test [830-999]

    The embargo prevents feature lookback from leaking future info.
    """
    splits = []
    fold_size = (n_days - int(n_days * min_train_pct)) // n_folds

    for fold in range(n_folds):
        test_end = n_days - fold * fold_size
        test_start = test_end - fold_size
        train_end = test_start - embargo

        if train_end < int(n_days * min_train_pct * 0.5):
            continue

        train_range = range(0, train_end)
        test_range = range(test_start, test_end)
        splits.append((train_range, test_range))

    splits.reverse()  # Chronological order
    return splits


# ═══════════════════════════════════════════════════════════════
#  TRAINING LOOP
# ═══════════════════════════════════════════════════════════════

def train_single_agent(
    agent: EnsembleAgent,
    reward_fn,
    stock_data: Dict[str, pd.DataFrame],
    cross_df: pd.DataFrame,
    train_range: range,
    extractor: OrthogonalFeatureExtractor,
    verbose: bool = True,
) -> dict:
    """
    Train a single agent on the specified data range.

    Args:
        agent: EnsembleAgent to train
        reward_fn: Reward function (momentum, mean_rev, or risk_adj)
        stock_data: Dict of symbol → DataFrame
        cross_df: Cross-asset data
        train_range: Range of indices to train on
        extractor: Feature extractor instance
        verbose: Print progress

    Returns:
        Training stats dict
    """
    total_episodes = 0
    total_reward = 0
    prev_actions = {}  # Track previous action per symbol for transaction costs

    nifty_prices = cross_df["^NSEI"].values if "^NSEI" in cross_df.columns else None
    vix_series = cross_df["^INDIAVIX"].values if "^INDIAVIX" in cross_df.columns else None
    banknifty = cross_df["^NSEBANK"].values if "^NSEBANK" in cross_df.columns else None

    for symbol, df in stock_data.items():
        prices = df["Close"].values
        volumes = df["Volume"].values if "Volume" in df.columns else None
        returns = np.diff(np.log(prices))

        if symbol not in prev_actions:
            prev_actions[symbol] = 2  # Start as HOLD

        n_valid = 0
        for i in train_range:
            if i < LOOKBACK or i >= len(prices) - FORWARD_WINDOW:
                continue

            # Extract features
            window_p = prices[:i + 1]
            window_v = volumes[:i + 1] if volumes is not None else None
            nifty_w = nifty_prices[:i + 1] if nifty_prices is not None and len(nifty_prices) > i else None
            vix_w = vix_series[:i + 1] if vix_series is not None and len(vix_series) > i else None
            day_of_week = df.index[i].weekday() if hasattr(df.index[i], 'weekday') else 2

            state = extractor.extract(
                window_p, window_v, symbol, nifty_w, vix_w, None, day_of_week
            )

            # Get action
            action, conf, val = agent.get_action(state)

            # Compute reward
            fwd_returns = returns[i:i + FORWARD_WINDOW]
            if len(fwd_returns) < FORWARD_WINDOW:
                continue

            # Get context for reward function
            vol_20d = float(np.std(returns[max(0, i - 20):i]) * np.sqrt(252)) if i > 20 else 0.15
            zscore = 0.0
            if i >= 50:
                mean_50 = np.mean(prices[i - 50:i])
                std_50 = np.std(prices[i - 50:i])
                if std_50 > 0:
                    zscore = (prices[i] - mean_50) / std_50

            # Call the specific reward function
            if reward_fn.__name__ == "reward_mean_reversion":
                reward = reward_fn(fwd_returns, action, prev_actions[symbol], zscore, vol_20d)
            elif reward_fn.__name__ == "reward_risk_adjusted":
                reward = reward_fn(fwd_returns, action, prev_actions[symbol], vol_20d)
            else:
                reward = reward_fn(fwd_returns, action, prev_actions[symbol], vol_20d)

            # Next state
            if i + 1 < len(prices) - FORWARD_WINDOW:
                next_p = prices[:i + 2]
                next_v = volumes[:i + 2] if volumes is not None else None
                next_nifty = nifty_prices[:i + 2] if nifty_prices is not None and len(nifty_prices) > i + 1 else None
                next_vix = vix_series[:i + 2] if vix_series is not None and len(vix_series) > i + 1 else None
                next_state = extractor.extract(
                    next_p, next_v, symbol, next_nifty, next_vix, None, (day_of_week + 1) % 5
                )
                done = False
            else:
                next_state = state
                done = True

            agent.store(state, action, reward, next_state, done)
            prev_actions[symbol] = action
            total_reward += reward
            total_episodes += 1
            n_valid += 1

            # Train every BATCH_SIZE episodes
            if total_episodes % BATCH_SIZE == 0:
                result = agent.train_batch()
                if verbose and result.get("trained") and total_episodes % (BATCH_SIZE * 10) == 0:
                    avg_r = total_reward / total_episodes
                    print(f"      [{agent.name}] Step {total_episodes:5d} | "
                          f"Loss: {result.get('loss', 0):.4f} | "
                          f"AvgR: {avg_r:+.3f} | "
                          f"Entropy: {result.get('entropy', 0):.3f}")

        if verbose and n_valid > 0:
            print(f"    {symbol}: {n_valid} episodes trained")

    # Final batch
    agent.train_batch()

    return {
        "total_episodes": total_episodes,
        "avg_reward": total_reward / max(total_episodes, 1),
    }


# ═══════════════════════════════════════════════════════════════
#  EVALUATION
# ═══════════════════════════════════════════════════════════════

def evaluate_ensemble(
    engine: EnsembleEngine,
    stock_data: Dict[str, pd.DataFrame],
    cross_df: pd.DataFrame,
    test_range: range,
    extractor: OrthogonalFeatureExtractor,
) -> dict:
    """
    Evaluate ensemble on test data. Returns performance metrics.
    """
    trades = []
    nifty_prices = cross_df["^NSEI"].values if "^NSEI" in cross_df.columns else None
    vix_series = cross_df["^INDIAVIX"].values if "^INDIAVIX" in cross_df.columns else None

    for symbol, df in stock_data.items():
        prices = df["Close"].values
        volumes = df["Volume"].values if "Volume" in df.columns else None
        returns = np.diff(np.log(prices))

        for i in test_range:
            if i < LOOKBACK or i >= len(prices) - FORWARD_WINDOW:
                continue

            window_p = prices[:i + 1]
            window_v = volumes[:i + 1] if volumes is not None else None
            nifty_w = nifty_prices[:i + 1] if nifty_prices is not None and len(nifty_prices) > i else None
            vix_w = vix_series[:i + 1] if vix_series is not None and len(vix_series) > i else None
            day_of_week = df.index[i].weekday() if hasattr(df.index[i], 'weekday') else 2

            features = extractor.extract(
                window_p, window_v, symbol, nifty_w, vix_w, None, day_of_week
            )

            signal = engine.generate_signal(features, symbol)

            if signal["action"] == "BUY":
                fwd_ret = float(np.sum(returns[i:i + FORWARD_WINDOW]))
                pnl = fwd_ret - TRANSACTION_COST
                vol_20d = float(np.std(returns[max(0, i - 20):i]) * np.sqrt(252)) if i > 20 else 0.15

                # Determine regime
                ret_60d = (prices[i] / prices[max(0, i - 60)] - 1) if i >= 60 else 0
                if ret_60d > 0.05:
                    regime = "BULL"
                elif ret_60d < -0.05:
                    regime = "BEAR"
                else:
                    regime = "SIDEWAYS"

                trades.append({
                    "symbol": symbol,
                    "date_idx": i,
                    "action": signal["action"],
                    "confidence": signal["confidence"],
                    "pnl": pnl,
                    "fwd_return": fwd_ret,
                    "volatility": vol_20d,
                    "regime": regime,
                    "agreement": signal["ensemble"]["buy_votes"],
                    "disagreement": signal["ensemble"]["disagreement"],
                })

    if not trades:
        return {"n_trades": 0, "win_rate": 0, "total_return": 0}

    df_trades = pd.DataFrame(trades)

    # Overall metrics
    n_trades = len(df_trades)
    wins = (df_trades["pnl"] > 0).sum()
    win_rate = wins / n_trades if n_trades > 0 else 0
    total_return = df_trades["pnl"].sum()
    avg_pnl = df_trades["pnl"].mean()
    profit_factor = abs(df_trades[df_trades["pnl"] > 0]["pnl"].sum() /
                       df_trades[df_trades["pnl"] < 0]["pnl"].sum()) if (df_trades["pnl"] < 0).any() else 999

    # Regime breakdown
    regime_stats = {}
    for regime in ["BULL", "SIDEWAYS", "BEAR"]:
        regime_trades = df_trades[df_trades["regime"] == regime]
        if len(regime_trades) > 0:
            r_wins = (regime_trades["pnl"] > 0).sum()
            regime_stats[regime] = {
                "n_trades": len(regime_trades),
                "win_rate": round(r_wins / len(regime_trades), 4),
                "avg_pnl": round(regime_trades["pnl"].mean(), 6),
                "total_pnl": round(regime_trades["pnl"].sum(), 6),
            }

    # Agreement analysis
    unanimous_trades = df_trades[df_trades["agreement"] == 3]
    majority_trades = df_trades[df_trades["agreement"] == 2]

    agreement_stats = {
        "unanimous_3_3": {
            "n_trades": len(unanimous_trades),
            "win_rate": round((unanimous_trades["pnl"] > 0).mean(), 4) if len(unanimous_trades) > 0 else 0,
            "avg_pnl": round(unanimous_trades["pnl"].mean(), 6) if len(unanimous_trades) > 0 else 0,
        },
        "majority_2_3": {
            "n_trades": len(majority_trades),
            "win_rate": round((majority_trades["pnl"] > 0).mean(), 4) if len(majority_trades) > 0 else 0,
            "avg_pnl": round(majority_trades["pnl"].mean(), 6) if len(majority_trades) > 0 else 0,
        },
    }

    return {
        "n_trades": n_trades,
        "win_rate": round(win_rate, 4),
        "total_return": round(total_return, 6),
        "avg_pnl_per_trade": round(avg_pnl, 6),
        "profit_factor": round(profit_factor, 3),
        "regime_stats": regime_stats,
        "agreement_stats": agreement_stats,
    }


# ═══════════════════════════════════════════════════════════════
#  PERMUTATION TEST
# ═══════════════════════════════════════════════════════════════

def permutation_test(
    real_return: float,
    stock_data: Dict[str, pd.DataFrame],
    test_range: range,
    n_permutations: int = 1000,
) -> dict:
    """
    Permutation test: shuffle trade entry dates and see how often
    random timing achieves the same return as the model.

    If random timing beats the model > 5% of the time,
    the edge is NOT statistically significant.
    """
    print(f"\n  🔬 Running permutation test ({n_permutations} shuffles)...")

    random_returns = []

    for perm in range(n_permutations):
        perm_return = 0
        n_random_trades = 0

        for symbol, df in stock_data.items():
            prices = df["Close"].values
            returns = np.diff(np.log(prices))

            valid_indices = [i for i in test_range
                            if LOOKBACK <= i < len(prices) - FORWARD_WINDOW]

            if not valid_indices:
                continue

            # Random entry: ~20% of days (roughly matching model's trade frequency)
            n_entries = max(1, len(valid_indices) // 5)
            random_entries = np.random.choice(valid_indices, size=n_entries, replace=False)

            for i in random_entries:
                fwd_ret = float(np.sum(returns[i:i + FORWARD_WINDOW]))
                perm_return += fwd_ret - TRANSACTION_COST
                n_random_trades += 1

        if n_random_trades > 0:
            random_returns.append(perm_return)

        if (perm + 1) % 200 == 0:
            print(f"    Permutation {perm + 1}/{n_permutations}...")

    random_returns = np.array(random_returns)

    # p-value: fraction of random returns >= model return
    p_value = np.mean(random_returns >= real_return)

    return {
        "real_return": round(real_return, 6),
        "random_mean": round(float(np.mean(random_returns)), 6),
        "random_std": round(float(np.std(random_returns)), 6),
        "random_median": round(float(np.median(random_returns)), 6),
        "p_value": round(float(p_value), 4),
        "significant": p_value < 0.05,
        "n_permutations": n_permutations,
        "interpretation": (
            f"Model return: {real_return:.4%} | Random mean: {np.mean(random_returns):.4%} | "
            f"p-value: {p_value:.4f} | "
            f"{'✅ SIGNIFICANT (p < 0.05) — edge is real' if p_value < 0.05 else '❌ NOT SIGNIFICANT — could be random'}"
        ),
    }


# ═══════════════════════════════════════════════════════════════
#  MAIN TRAINING
# ═══════════════════════════════════════════════════════════════

def train(run_permutation: bool = False, run_regime: bool = True):
    """Full ensemble training with walk-forward CV."""

    print("=" * 70)
    print("  MIME V8 — Ensemble Training with Statistical Validation")
    print("=" * 70)
    start_time = time.time()

    # Load data
    stock_data, cross_df = load_data()

    if not stock_data:
        print("  ❌ No data loaded. Exiting.")
        return

    # Determine data length (use shortest series)
    min_len = min(len(df) for df in stock_data.values())
    print(f"\n  Data range: {min_len} trading days")

    # Walk-forward splits
    splits = purged_walk_forward_splits(min_len, n_folds=3, embargo=EMBARGO_DAYS)
    print(f"  Walk-forward folds: {len(splits)}")
    for i, (train_r, test_r) in enumerate(splits):
        print(f"    Fold {i+1}: Train [{train_r.start}-{train_r.stop}] | "
              f"Embargo [{train_r.stop}-{test_r.start}] | "
              f"Test [{test_r.start}-{test_r.stop}]")

    # Create ensemble
    engine = EnsembleEngine(state_dim=FEATURE_DIM, mode="LONG_ONLY")
    extractor = OrthogonalFeatureExtractor()

    # Reward function mapping
    reward_fns = {
        "momentum": reward_momentum,
        "mean_rev": reward_mean_reversion,
        "risk_adj": reward_risk_adjusted,
    }

    all_fold_results = []

    for fold_idx, (train_range, test_range) in enumerate(splits):
        print(f"\n{'━' * 70}")
        print(f"  FOLD {fold_idx + 1}/{len(splits)}")
        print(f"{'━' * 70}")

        # Train each agent with its reward function
        for name, agent in engine.agents.items():
            print(f"\n  🏋 Training [{name}] agent...")
            reward_fn = reward_fns[name]

            stats = train_single_agent(
                agent=agent,
                reward_fn=reward_fn,
                stock_data=stock_data,
                cross_df=cross_df,
                train_range=train_range,
                extractor=extractor,
                verbose=True,
            )
            print(f"    Done: {stats['total_episodes']} episodes | "
                  f"Avg reward: {stats['avg_reward']:+.4f}")

        # Evaluate ensemble on test data
        print(f"\n  📊 Evaluating ensemble on test fold...")
        eval_result = evaluate_ensemble(
            engine=engine,
            stock_data=stock_data,
            cross_df=cross_df,
            test_range=test_range,
            extractor=extractor,
        )

        print(f"\n  Fold {fold_idx + 1} Results:")
        print(f"    Trades: {eval_result['n_trades']}")
        print(f"    Win Rate: {eval_result['win_rate']:.1%}")
        print(f"    Total Return: {eval_result['total_return']:.4%}")
        print(f"    Avg PnL/Trade: {eval_result['avg_pnl_per_trade']:.4%}")
        print(f"    Profit Factor: {eval_result['profit_factor']:.2f}")

        if run_regime and eval_result.get("regime_stats"):
            print(f"\n    Regime Breakdown:")
            print(f"    {'Regime':<12} {'Trades':>7} {'WinRate':>8} {'AvgPnL':>10} {'TotalPnL':>10}")
            print(f"    {'─' * 50}")
            for regime, stats in eval_result["regime_stats"].items():
                print(f"    {regime:<12} {stats['n_trades']:>7} "
                      f"{stats['win_rate']:>8.1%} {stats['avg_pnl']:>+10.4%} "
                      f"{stats['total_pnl']:>+10.4%}")

        if eval_result.get("agreement_stats"):
            print(f"\n    Agreement Analysis:")
            for key, stats in eval_result["agreement_stats"].items():
                if stats["n_trades"] > 0:
                    print(f"    {key}: {stats['n_trades']} trades | "
                          f"WR={stats['win_rate']:.1%} | AvgPnL={stats['avg_pnl']:+.4%}")

        all_fold_results.append(eval_result)

        # Permutation test on last fold
        if run_permutation and fold_idx == len(splits) - 1:
            perm_result = permutation_test(
                real_return=eval_result["total_return"],
                stock_data=stock_data,
                test_range=test_range,
                n_permutations=1000,
            )
            print(f"\n  🔬 Permutation Test:")
            print(f"    {perm_result['interpretation']}")

    # ── Save models ──
    engine.save_all()

    # ── Cross-fold summary ──
    print(f"\n{'═' * 70}")
    print(f"  CROSS-FOLD SUMMARY")
    print(f"{'═' * 70}")

    avg_wr = np.mean([r["win_rate"] for r in all_fold_results])
    avg_pf = np.mean([r["profit_factor"] for r in all_fold_results if r["profit_factor"] < 100])
    avg_ret = np.mean([r["total_return"] for r in all_fold_results])
    total_trades = sum(r["n_trades"] for r in all_fold_results)

    print(f"  Total Trades (all folds): {total_trades}")
    print(f"  Avg Win Rate: {avg_wr:.1%}")
    print(f"  Avg Profit Factor: {avg_pf:.2f}")
    print(f"  Avg Fold Return: {avg_ret:.4%}")
    print(f"  Training Time: {time.time() - start_time:.0f}s")

    # Verdict
    print(f"\n  {'─' * 50}")
    if avg_wr > 0.45 and avg_pf > 1.2:
        print(f"  ✅ VERDICT: Model shows promise. Proceed to paper trading.")
    elif avg_wr > 0.40:
        print(f"  ⚠ VERDICT: Marginal edge. More data or feature work needed.")
    else:
        print(f"  ❌ VERDICT: No clear edge. Simplify before adding complexity.")
    print(f"  {'─' * 50}")


if __name__ == "__main__":
    run_perm = "--permutation" in sys.argv
    run_regime = "--regime-analysis" in sys.argv or True  # Always run regime

    train(run_permutation=run_perm, run_regime=run_regime)
