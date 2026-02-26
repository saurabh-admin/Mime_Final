#!/usr/bin/env python3
"""
STEP 1: daily_signals.py — Run every day after 3:30 PM IST
Generates trading signals for tomorrow's Indian market session.

Usage:
    python daily_signals.py              # Full analysis
    python daily_signals.py --quick      # Just signals, no details
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yfinance as yf
from datetime import datetime, timedelta
import json
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION
# ============================================================

NIFTY50 = [
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
    'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'BAJFINANCE.NS', 'ITC.NS',
    'KOTAKBANK.NS', 'LT.NS', 'AXISBANK.NS', 'ASIANPAINT.NS', 'MARUTI.NS',
    'SUNPHARMA.NS', 'WIPRO.NS', 'HCLTECH.NS', 'NTPC.NS', 'POWERGRID.NS',
    'TITAN.NS', 'ULTRACEMCO.NS', 'ADANIENT.NS', 'NESTLEIND.NS', 'M&M.NS',
    'BAJAJFINSV.NS', 'DRREDDY.NS', 'CIPLA.NS', 'APOLLOHOSP.NS', 'TATASTEEL.NS',
    'JSWSTEEL.NS', 'ONGC.NS', 'COALINDIA.NS', 'TECHM.NS',
]

CROSS_ASSETS = {'^NSEI': 'NIFTY', '^NSEBANK': 'BankNIFTY', '^INDIAVIX': 'VIX',
                'GC=F': 'Gold', '^GSPC': 'S&P500', 'USDINR=X': 'USD/INR'}

SECTORS = {
    'Banking': ['HDFCBANK', 'ICICIBANK', 'SBIN', 'KOTAKBANK', 'AXISBANK'],
    'IT': ['TCS', 'INFY', 'WIPRO', 'HCLTECH', 'TECHM'],
    'Energy': ['RELIANCE', 'ONGC', 'NTPC', 'POWERGRID', 'COALINDIA'],
    'Metals': ['TATASTEEL', 'JSWSTEEL'],
    'Auto': ['MARUTI', 'M&M'],
    'Pharma': ['SUNPHARMA', 'DRREDDY', 'CIPLA', 'APOLLOHOSP'],
    'FMCG': ['HINDUNILVR', 'ITC', 'NESTLEIND'],
    'FinServ': ['BAJFINANCE', 'BAJAJFINSV'],
    'Infra': ['LT', 'ULTRACEMCO', 'ADANIENT'],
    'Consumer': ['TITAN', 'ASIANPAINT'],
}

def flatten_cols(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


# ============================================================
# FEATURE COMPUTATION
# ============================================================

def compute_hurst(prices, lag_max=20):
    try:
        log_p = np.log(prices)
        lags = range(2, min(lag_max, len(log_p) // 2))
        tau = [np.std(log_p[lag:] - log_p[:-lag]) for lag in lags]
        if len(tau) < 3:
            return 0.5
        slope, _ = np.polyfit(np.log(list(lags)), np.log(tau), 1)
        return np.clip(slope, 0.0, 1.0)
    except:
        return 0.5


def compute_features(df, nifty_df=None, vix_df=None):
    """Compute 10 orthogonal features for latest bar"""
    close = df['Close'].values.astype(float)
    volume = df['Volume'].values.astype(float)
    high = df['High'].values.astype(float)
    low = df['Low'].values.astype(float)

    if len(close) < 65:
        return None

    idx = len(close) - 1
    f = {}

    # 1. Momentum 20d
    f['momentum_20d'] = close[idx] / close[idx - 20] - 1

    # 2. Mean reversion Z
    sma50 = np.mean(close[idx-50:idx])
    std50 = np.std(close[idx-50:idx])
    f['mean_rev_z'] = (close[idx] - sma50) / (std50 + 1e-8)

    # 3. Vol regime
    rets = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
    f['vol_regime'] = np.std(rets[-20:]) / (np.std(rets) + 1e-8)

    # 4. Volume confirmation
    f['volume_confirm'] = volume[idx] / (np.mean(volume[idx-20:idx]) + 1e-8)

    # 5. Hurst
    f['hurst'] = compute_hurst(close[max(0, idx-100):idx+1])

    # 6. Cross-asset rotation
    f['cross_asset_rotation'] = 0.0
    if nifty_df is not None:
        nc = nifty_df['Close'].values.astype(float)
        if len(nc) > 20:
            s_ret = close[idx] / close[idx-20] - 1
            n_ret = nc[-1] / nc[-21] - 1
            f['cross_asset_rotation'] = s_ret - n_ret

    # 7. VIX regime
    f['vix_regime'] = 0.0
    if vix_df is not None:
        vc = vix_df['Close'].values.astype(float)
        if len(vc) > 60:
            v_mean = np.mean(vc[-60:])
            v_std = np.std(vc[-60:])
            f['vix_regime'] = (vc[-1] - v_mean) / (v_std + 1e-8)

    # 8. Calendar
    f['calendar_effect'] = datetime.now().weekday() / 4.0

    # 9. Dist 52w high
    high_52w = np.max(high[max(0, idx-252):idx+1])
    f['dist_52w_high'] = (close[idx] - high_52w) / (high_52w + 1e-8)

    # 10. Sector relative strength (beta proxy)
    f['sector_rel_strength'] = 0.0
    if nifty_df is not None:
        nc = nifty_df['Close'].values.astype(float)
        if len(nc) > 60:
            s_rets = np.diff(close[idx-60:idx+1]) / close[idx-60:idx]
            n_rets = np.diff(nc[-61:]) / nc[-61:-1]
            ml = min(len(s_rets), len(n_rets))
            if ml > 20:
                cov = np.cov(s_rets[:ml], n_rets[:ml])
                f['sector_rel_strength'] = cov[0,1] / (cov[1,1] + 1e-8) - 1.0

    return f


def ensemble_vote(features):
    """3-model ensemble using feature thresholds (works without trained neural net)"""

    votes = {}

    # --- Momentum Model ---
    score = 0
    if features['momentum_20d'] > 0.03: score += 2
    elif features['momentum_20d'] > 0.01: score += 1
    elif features['momentum_20d'] < -0.03: score -= 2
    elif features['momentum_20d'] < -0.01: score -= 1
    if features['hurst'] > 0.55: score += 1
    if features['volume_confirm'] > 1.2: score += 1
    if features['cross_asset_rotation'] > 0.02: score += 1
    elif features['cross_asset_rotation'] < -0.02: score -= 1
    votes['momentum'] = 'BUY' if score >= 3 else ('SELL' if score <= -2 else 'HOLD')

    # --- Mean Reversion Model ---
    score = 0
    z = features['mean_rev_z']
    if z < -2.0: score += 3
    elif z < -1.5: score += 2
    elif z < -1.0: score += 1
    elif z > 2.0: score -= 3
    elif z > 1.5: score -= 2
    elif z > 1.0: score -= 1
    if features['hurst'] < 0.45:
        score += 1 if z < 0 else -1
    if features['dist_52w_high'] < -0.15: score += 1
    votes['mean_rev'] = 'BUY' if score >= 2 else ('SELL' if score <= -2 else 'HOLD')

    # --- Risk-Adjusted Model ---
    score = 0
    if features['vol_regime'] < 0.85: score += 1
    elif features['vol_regime'] > 1.3: score -= 1
    if features['vix_regime'] < -0.5: score += 1
    elif features['vix_regime'] > 1.0: score -= 2
    if features['momentum_20d'] > 0.02 and features['vol_regime'] < 1.0: score += 2
    elif features['momentum_20d'] < -0.02 and features['vol_regime'] > 1.2: score -= 2
    if features['volume_confirm'] > 1.5 and features['momentum_20d'] > 0: score += 1
    votes['risk_adj'] = 'BUY' if score >= 2 else ('SELL' if score <= -2 else 'HOLD')

    # --- Ensemble ---
    counts = {'BUY': 0, 'SELL': 0, 'HOLD': 0}
    for v in votes.values():
        counts[v] += 1

    if counts['BUY'] == 3:
        signal, conf = 'STRONG BUY', 'HIGH'
    elif counts['SELL'] == 3:
        signal, conf = 'STRONG SELL', 'HIGH'
    elif counts['BUY'] >= 2:
        signal, conf = 'BUY', 'MEDIUM'
    elif counts['SELL'] >= 2:
        signal, conf = 'SELL', 'MEDIUM'
    else:
        signal, conf = 'HOLD', 'LOW'

    return signal, conf, votes, counts


def compute_atr(df, period=20):
    """Average True Range for stop-loss calculation"""
    h = df['High'].tail(period).values.astype(float)
    l = df['Low'].tail(period).values.astype(float)
    c = df['Close'].tail(period + 1).values.astype(float)
    tr = np.maximum(h - l, np.maximum(abs(h - c[:-1]), abs(l - c[:-1])))
    return float(np.mean(tr))


# ============================================================
# MAIN
# ============================================================

def main():
    quick = '--quick' in sys.argv
    tomorrow = (datetime.now() + timedelta(days=1)).strftime('%B %d, %Y')

    print("=" * 78)
    print(f"  MIME V8 — DAILY SIGNALS FOR {tomorrow}")
    print(f"  Run at: {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
    print("=" * 78)

    # --- Download Data ---
    print("\n📡 Downloading data...")
    start = datetime.now() - timedelta(days=300)
    end = datetime.now()

    cross_data = {}
    for sym, name in CROSS_ASSETS.items():
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 50:
                cross_data[sym] = df
                c = df['Close'].values.astype(float)
                chg = (c[-1] / c[-2] - 1) * 100
                print(f"  ✅ {name:12s} {c[-1]:>10.2f}  ({chg:+.2f}%)")
        except:
            pass

    stock_data = {}
    for sym in NIFTY50:
        try:
            df = flatten_cols(yf.download(sym, start=start, end=end, progress=False))
            if len(df) > 100:
                stock_data[sym] = df
        except:
            pass
    print(f"  ✅ {len(stock_data)} stocks loaded")

    nifty_df = cross_data.get('^NSEI')
    vix_df = cross_data.get('^INDIAVIX')

    # --- Market Regime ---
    print("\n" + "=" * 78)
    print("📊 MARKET REGIME")
    print("=" * 78)

    if nifty_df is not None:
        nc = nifty_df['Close'].values.astype(float)
        spot = nc[-1]
        ret_1d = (nc[-1] / nc[-2] - 1) * 100
        ret_5d = (nc[-1] / nc[-5] - 1) * 100
        ret_20d = (nc[-1] / nc[-20] - 1) * 100
        sma20 = np.mean(nc[-20:])
        sma50 = np.mean(nc[-50:])

        delta = np.diff(nc[-15:])
        gain = np.mean([d for d in delta if d > 0]) if any(d > 0 for d in delta) else 0
        loss = abs(np.mean([d for d in delta if d < 0])) if any(d < 0 for d in delta) else 1e-8
        rsi = 100 - (100 / (1 + gain / loss))

        daily_vol = np.std(np.diff(nc[-21:]) / nc[-21:-1]) * np.sqrt(252) * 100

        if rsi > 70 and spot > sma20:
            regime = "🔴 OVERBOUGHT"
        elif rsi < 30 and spot < sma20:
            regime = "🟢 OVERSOLD"
        elif spot > sma50 and ret_20d > 2:
            regime = "🟢 BULLISH"
        elif spot < sma50 and ret_20d < -2:
            regime = "🔴 BEARISH"
        else:
            regime = "⚪ SIDEWAYS"

        print(f"\n  NIFTY: {spot:,.2f}  |  1D: {ret_1d:+.2f}%  5D: {ret_5d:+.2f}%  20D: {ret_20d:+.2f}%")
        print(f"  RSI: {rsi:.1f}  |  Vol: {daily_vol:.1f}%  |  SMA20: {sma20:,.0f} ({'above' if spot > sma20 else 'BELOW'})  SMA50: {sma50:,.0f} ({'above' if spot > sma50 else 'BELOW'})")
        print(f"  REGIME: {regime}")

    if vix_df is not None:
        vc = vix_df['Close'].values.astype(float)
        vix_val = vc[-1]
        vix_avg = np.mean(vc[-20:])
        print(f"  VIX: {vix_val:.2f}  (20D avg: {vix_avg:.2f})  {'⚠️ ELEVATED' if vix_val > 18 else '✅ CALM' if vix_val < 14 else '→ Normal'}")

    # --- Scan All Stocks ---
    print("\n" + "=" * 78)
    print("🧠 ENSEMBLE SIGNALS")
    print("=" * 78)

    results = []
    for sym, df in stock_data.items():
        try:
            feat = compute_features(df, nifty_df, vix_df)
            if feat is None:
                continue
            signal, conf, votes, counts = ensemble_vote(feat)
            c = df['Close'].values.astype(float)
            chg = (c[-1] / c[-2] - 1) * 100
            atr = compute_atr(df)

            results.append({
                'symbol': sym.replace('.NS', ''),
                'price': c[-1],
                'chg': chg,
                'signal': signal,
                'confidence': conf,
                'votes': votes,
                'counts': counts,
                'features': feat,
                'atr': atr,
            })
        except:
            pass

    # Sort: BUYs first, then HOLDs, then SELLs
    order = {'STRONG BUY': 0, 'BUY': 1, 'HOLD': 2, 'SELL': 3, 'STRONG SELL': 4}
    results.sort(key=lambda x: (order.get(x['signal'], 5), -abs(x['features']['momentum_20d'])))

    buys = [r for r in results if 'BUY' in r['signal']]
    sells = [r for r in results if 'SELL' in r['signal']]
    holds = [r for r in results if r['signal'] == 'HOLD']

    # Signal table
    print(f"\n  {'Stock':12s} {'Price':>9s} {'Chg':>7s} {'Signal':>12s} {'Conf':>6s}  {'Mom':>5s} {'MR':>5s} {'RA':>5s}")
    print("  " + "-" * 72)
    for r in results:
        print(f"  {r['symbol']:12s} {r['price']:>9.2f} {r['chg']:>+6.2f}% {r['signal']:>12s} {r['confidence']:>6s}  "
              f"{r['votes']['momentum']:>5s} {r['votes']['mean_rev']:>5s} {r['votes']['risk_adj']:>5s}")
    print("  " + "-" * 72)
    print(f"  Total: {len(buys)} BUY  |  {len(holds)} HOLD  |  {len(sells)} SELL")

    # --- Detailed BUY signals ---
    if buys:
        print("\n" + "=" * 78)
        print("🟢 TRADE CANDIDATES FOR TOMORROW")
        print("=" * 78)

        for r in buys:
            f = r['features']
            entry = r['price']
            sl = entry - 1.5 * r['atr']
            t1 = entry + 2.0 * r['atr']
            t2 = entry + 3.0 * r['atr']
            rr = (t1 - entry) / (entry - sl)

            print(f"\n  {'✅✅' if 'STRONG' in r['signal'] else '✅'} {r['symbol']} @ ₹{entry:,.2f}  |  {r['signal']} ({r['confidence']})")
            print(f"     Mom: {f['momentum_20d']:+.2%}  Z: {f['mean_rev_z']:+.2f}  Vol: {f['vol_regime']:.2f}x  "
                  f"Hurst: {f['hurst']:.3f}  vsNIFTY: {f['cross_asset_rotation']:+.2%}")
            print(f"     Entry: ₹{entry:,.2f}  |  SL: ₹{sl:,.2f} ({(sl-entry)/entry*100:+.1f}%)  |  "
                  f"T1: ₹{t1:,.2f} ({(t1-entry)/entry*100:+.1f}%)  |  T2: ₹{t2:,.2f}  |  R:R = 1:{rr:.1f}")

            if not quick:
                print(f"     Votes: Momentum={r['votes']['momentum']}, MeanRev={r['votes']['mean_rev']}, RiskAdj={r['votes']['risk_adj']}")
                if f['vol_regime'] > 1.3:
                    print(f"     ⚠️ HIGH VOLATILITY — reduce position size")
                if f['mean_rev_z'] > 1.5:
                    print(f"     ⚠️ OVERBOUGHT Z={f['mean_rev_z']:+.2f} — momentum may stall")
                if f['volume_confirm'] > 1.5:
                    print(f"     ✅ Strong volume confirmation ({f['volume_confirm']:.1f}x avg)")
    else:
        print(f"\n  ⚠️ NO BUY SIGNALS — Stay in cash. The model finds no high-conviction entries.")

    # --- Sells to avoid ---
    if sells and not quick:
        print(f"\n  🔴 AVOID / SHORT CANDIDATES:")
        for r in sells[:5]:
            f = r['features']
            print(f"     {r['symbol']:12s} @ ₹{r['price']:>9,.2f}  |  {r['signal']}  |  Mom={f['momentum_20d']:+.2%}  Z={f['mean_rev_z']:+.2f}")

    # --- Options ---
    if nifty_df is not None and vix_df is not None:
        print("\n" + "=" * 78)
        print("🎯 NIFTY OPTIONS IDEA")
        print("=" * 78)

        iv = vix_val / 100
        rv = np.std(np.diff(nc[-21:]) / nc[-21:-1]) * np.sqrt(252)
        vol_premium = iv - rv
        daily_move = spot * iv / np.sqrt(252)
        round_lvl = round(spot / 100) * 100

        print(f"\n  IV: {iv*100:.1f}%  RV: {rv*100:.1f}%  Premium: {vol_premium*100:+.1f}%")
        print(f"  Expected daily move: ±{daily_move:.0f} pts ({daily_move/spot*100:.2f}%)")
        print(f"  Range: {spot - daily_move:.0f} — {spot + daily_move:.0f}")

        if vol_premium > 0.03:
            print(f"  📋 Sell premium: Iron Condor {round_lvl - 100}/{round_lvl + 100}")
        elif vol_premium < -0.02:
            print(f"  📋 Buy premium: Long Straddle {round_lvl}")
        else:
            if ret_5d > 1.5:
                print(f"  📋 Bull Put Spread: {round_lvl - 100}/{round_lvl - 200}")
            elif ret_5d < -1.5:
                print(f"  📋 Bear Call Spread: {round_lvl + 100}/{round_lvl + 200}")
            else:
                print(f"  📋 Short Strangle (small): Sell {round_lvl - 100} PE + Sell {round_lvl + 100} CE")

    # --- Sector Heatmap ---
    if not quick:
        print("\n" + "=" * 78)
        print("📊 SECTOR HEATMAP")
        print("=" * 78)

        rd = {r['symbol']: r for r in results}
        print(f"\n  {'Sector':15s} {'Mom':>8s} {'Z-Score':>8s} {'Buys':>5s} {'Verdict':>12s}")
        print("  " + "-" * 52)
        for sector, stocks in SECTORS.items():
            sr = [rd[s] for s in stocks if s in rd]
            if not sr:
                continue
            avg_mom = np.mean([r['features']['momentum_20d'] for r in sr])
            avg_z = np.mean([r['features']['mean_rev_z'] for r in sr])
            nb = sum(1 for r in sr if 'BUY' in r['signal'])
            if avg_mom > 0.03 and nb > 0:
                v = "🟢 BULLISH"
            elif avg_mom < -0.03:
                v = "🔴 BEARISH"
            elif avg_z > 1.5:
                v = "⚠️ STRETCHED"
            elif avg_z < -1.5:
                v = "🔥 OVERSOLD"
            else:
                v = "⚪ NEUTRAL"
            print(f"  {sector:15s} {avg_mom:>+7.2%} {avg_z:>+7.2f}  {nb:>4d}  {v}")

    # --- Risk Warnings ---
    print("\n" + "=" * 78)
    print("⚠️  RISK CHECKLIST")
    print("=" * 78)
    print(f"  • Position size: 1-2% per trade (MEDIUM conf), 2-3% (HIGH conf)")
    print(f"  • Max exposure: 10% of capital across all positions")
    if vix_df is not None and vix_val > 16:
        print(f"  • VIX elevated ({vix_val:.1f}) — wider stops, smaller size")
    if nifty_df is not None and abs(ret_5d) > 3:
        print(f"  • NIFTY moved {ret_5d:+.1f}% in 5 days — mean reversion risk")
    print(f"  • Check overnight US/global news before 9:15 AM open")
    print(f"  • Always use stop losses — no exceptions")

    # --- Save ---
    os.makedirs('daily_output', exist_ok=True)
    date_str = datetime.now().strftime('%Y%m%d')
    output = {
        'date': date_str,
        'nifty': float(spot) if nifty_df is not None else None,
        'vix': float(vix_val) if vix_df is not None else None,
        'regime': regime if nifty_df is not None else 'UNKNOWN',
        'buys': [{
            'symbol': r['symbol'], 'price': r['price'], 'signal': r['signal'],
            'sl': r['price'] - 1.5 * r['atr'],
            'target1': r['price'] + 2.0 * r['atr'],
        } for r in buys],
        'sells': [r['symbol'] for r in sells],
        'total_scanned': len(results),
    }
    fname = f'daily_output/signals_{date_str}.json'
    with open(fname, 'w') as f_out:
        json.dump(output, f_out, indent=2, default=str)

    print(f"\n  📁 Saved to {fname}")
    print("=" * 78)
    print(f"  Done. Good luck tomorrow!")
    print("=" * 78)


if __name__ == '__main__':
    main()
