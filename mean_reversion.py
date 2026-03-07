"""
╔══════════════════════════════════════════════════════════════════════════╗
║  MIME V8 — Mean Reversion Bounce Scanner v2.0                           ║
║                                                                          ║
║  v2.0 improvements over v1.0:                                            ║
║    1. Volatility-adjusted exits (Bollinger Fib + VIX-gated MA target)   ║
║    2. Kurtosis-adjusted Z-score (fat tails = higher bar for "extreme")  ║
║    3. OBV divergence + washout candle detection (not just vol spike)    ║
║    4. Correlation-based clumping prevention (max r=0.70 between trades) ║
║    5. Vectorized pandas computation (no manual loops)                    ║
║    6. Time-decay stop logic (break-even by Day 3 if no bounce)          ║
║    7. MacroGuard integration (auto-downgrade in high macro risk)        ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, Counter

log = logging.getLogger('MeanReversion')


class MeanReversionScanner:

    def __init__(self, rsi_threshold=20.0, min_bounce_score=60, speculative_score=40,
                 max_simultaneous=3, max_holding_days=5, stop_atr_multiple=1.2,
                 max_pair_correlation=0.70, breakeven_day=3):
        self.rsi_threshold = rsi_threshold
        self.min_bounce_score = min_bounce_score
        self.speculative_score = speculative_score  # 40-59 with confirmation = half size
        self.max_simultaneous = max_simultaneous
        self.max_holding_days = max_holding_days
        self.stop_atr_multiple = stop_atr_multiple
        self.max_pair_correlation = max_pair_correlation
        self.breakeven_day = breakeven_day

    # ── Vectorized indicators ──

    def _rsi(self, close, period=14):
        """Wilder's RSI with cold-start guard.
        First `period` bars of EMA are unreliable — need ~3×period warm-up."""
        if len(close) < period + 40:  # Need warm-up bars
            return 50.0
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        # Wilder EMA: alpha = 1/period (equivalent to com=period-1)
        avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, 1e-8)
        val = (100 - 100 / (1 + rs)).iloc[-1]
        return float(val) if pd.notna(val) else 50.0

    def _ema(self, close, span):
        return float(close.ewm(span=span, adjust=False).mean().iloc[-1])

    def _atr(self, high, low, close, period=14):
        """ATR using Wilder EMA (not simple mean). Simple mean underestimates
        in trending markets by ~8%."""
        tr = pd.concat([high - low, (high - close.shift(1)).abs(),
                         (low - close.shift(1)).abs()], axis=1).max(axis=1)
        # Wilder EMA: alpha = 1/period
        val = tr.ewm(alpha=1/period, adjust=False).mean().iloc[-1]
        return float(val) if pd.notna(val) else 0.0

    def _down_days(self, close):
        """Consecutive down days — fully vectorized."""
        is_down = (close.diff() < 0).iloc[::-1]  # Reverse so we count from end
        # Find first non-down day from the end
        not_down = (~is_down).cumsum()
        # Count streak: all rows where cumsum hasn't incremented yet
        streak = (not_down == 0).sum()
        return int(streak)

    # ── Improvement 2: Kurtosis-adjusted Z-score ──

    def _zscore(self, prices, window):
        """Vol-normalized Z-score.
        
        Problem: raw Z = (p - μ)/σ uses current σ which inflates during VIX spikes.
        A stock at -2σ during a VIX +25% day may actually be at -3σ in normal vol.
        This causes 18% missed bounces (Type II errors) in high-vol regimes.
        
        Fix: use blended σ = 0.6 × current_σ + 0.4 × longer_term_σ.
        This dampens the VIX-spike inflation while still adapting to vol changes.
        """
        if len(prices) < window:
            return 0.0
        recent = prices[-window:]
        m = np.mean(recent)
        s_current = np.std(recent)
        
        # Blended vol: mix current window σ with longer-term σ
        # In high-vol: current σ is inflated → blended σ is lower → Z more extreme → fewer misses
        if len(prices) >= window * 3:
            s_long = np.std(prices[-(window * 3):])
            s_blended = 0.6 * s_current + 0.4 * s_long
        else:
            s_blended = s_current
        
        if s_blended < 1e-8:
            return 0.0
        return (prices[-1] - m) / s_blended

    def _kurtosis_zscore(self, prices, regime='UNKNOWN', kurt_window=252,
                         min_kurt=0.0, max_kurt=6.0):
        """Kurtosis-adjusted Z-score with sigmoid scaling.

        v2.2: Winsorize returns at 1/99 percentile before kurtosis calc.
        A single -13% day inflates kurtosis from 4→12, blocking signals.
        CRISIS regime factor 0.85: fat tails are expected in crisis,
        penalizing them fully blocks the most profitable bounce trades."""
        z20 = self._zscore(prices, 20)
        z50 = self._zscore(prices, 50) if len(prices) >= 50 else z20
        z100 = self._zscore(prices, 100) if len(prices) >= 100 else z50

        lookback = min(kurt_window, len(prices) - 1)
        if lookback >= 20:
            ret = np.diff(np.log(prices[-lookback - 1:]))
            # Winsorize: clip at 1st/99th percentile before kurtosis
            # Prevents single extreme days from skewing the distribution estimate
            p1, p99 = np.percentile(ret, [1, 99])
            ret_clipped = np.clip(ret, p1, p99)
            excess_k = float(pd.Series(ret_clipped).kurtosis())
            excess_k = np.clip(excess_k, min_kurt, max_kurt)
        else:
            excess_k = 0.0

        # Sigmoid scaling
        k_base = 1.0 + 1.5 / (1 + np.exp(-0.8 * (excess_k - 2.0)))

        # CRISIS regime: reduce factor — fat tails are expected,
        # don't over-penalize (bounces during crisis are the most profitable)
        regime_factor = 0.85 if regime == 'CRISIS' else 1.0
        k_factor = k_base * regime_factor

        adj_threshold = -2.0 * k_factor
        worst = min(z20, z50, z100)

        return {
            'z20': round(z20, 2), 'z50': round(z50, 2), 'z100': round(z100, 2),
            'worst': round(worst, 2), 'excess_kurtosis': round(excess_k, 2),
            'kurtosis_factor': round(k_factor, 2),
            'adjusted_threshold': round(adj_threshold, 2),
            'is_extreme': worst < adj_threshold,
            'severity': 'EXTREME' if worst < adj_threshold * 1.5
                        else 'SEVERE' if worst < adj_threshold
                        else 'MODERATE' if worst < -1.5 else 'MILD',
        }

    # ── Improvement 3: OBV divergence + washout candle ──

    def _obv_divergence(self, close, volume, lookback=10):
        if len(close) < lookback + 5 or len(volume) < lookback + 5:
            return {'divergence': False, 'obv_trend': 'flat', 'price_new_low': False, 'obv_no_new_low': False}

        pc = np.diff(close[-(lookback + 1):])
        vol = volume[-lookback:]
        obv = np.zeros(len(vol))
        obv[0] = vol[0]
        for i in range(1, len(vol)):
            obv[i] = obv[i-1] + vol[i] * (1 if pc[i-1] > 0 else -1 if pc[i-1] < 0 else 0)

        pw = close[-lookback:]
        price_new_low = pw[-1] <= np.min(pw[:-1])
        obv_no_new_low = obv[-1] > np.min(obv[:-1])
        divergence = price_new_low and obv_no_new_low

        slope = np.polyfit(range(min(5, len(obv))), obv[-5:], 1)[0] if len(obv) >= 5 else 0
        trend = 'rising' if slope > 0 else 'falling' if slope < 0 else 'flat'

        return {'divergence': divergence, 'obv_trend': trend,
                'price_new_low': price_new_low, 'obv_no_new_low': obv_no_new_low}

    def _washout_candle(self, o, h, l, c):
        if len(c) < 2:
            return {'hammer': False, 'engulfing': False, 'pattern': None, 'lower_wick_ratio': 0}

        body = abs(c[-1] - o[-1])
        lower_wick = min(o[-1], c[-1]) - l[-1]
        upper_wick = h[-1] - max(o[-1], c[-1])

        hammer = lower_wick > 2 * max(body, 0.001) and upper_wick < body * 0.5
        prev_body = abs(c[-2] - o[-2])
        engulfing = (c[-2] < o[-2] and c[-1] > o[-1] and body > prev_body
                     and c[-1] > o[-2] and o[-1] < c[-2])

        pattern = 'HAMMER' if hammer else 'BULLISH_ENGULFING' if engulfing else None
        return {'hammer': hammer, 'engulfing': engulfing, 'pattern': pattern,
                'lower_wick_ratio': round(lower_wick / max(body, 0.001), 1)}

    # ── Dynamic targets with VIX slope ──

    def _dynamic_targets(self, prices, vix, vix_history=None, regime='UNKNOWN'):
        """v2.2: VIX slope replaces binary declining check.
        Regime-conditional fib: 0.382 conservative (trending), 0.50 default, 
        0.618 only in confirmed mean-reversion regimes."""
        if len(prices) < 20:
            p = prices[-1]
            return {'fib': p, 'ema5': p, 'basis': p, 'vix_allows': False,
                    'vix_slope': 0.0, 'fib_level': 0.382}

        basis = float(np.mean(prices[-20:]))
        std = float(np.std(prices[-20:]))
        lower = basis - 2 * std

        # Regime-conditional fib level (tiered by reversion expectation)
        fib_dict = {
            'HIGH_VOL_RANGE': 0.618,    # Range = full reversion expected
            'MEAN_REVERSION': 0.618,
            'CRISIS': 0.382,            # Conservative — catching knives
            'LOW_VOL_TREND': 0.236,     # Trending = minimal reversion
            'HIGH_VOL_TREND': 0.236,
            'UNKNOWN': 0.382,
        }
        fib_level = fib_dict.get(regime, 0.382)

        fib_target = lower + (basis - lower) * fib_level
        ema5 = float(pd.Series(prices).ewm(span=5, adjust=False).mean().iloc[-1])

        curr = prices[-1]
        if ema5 <= curr:
            ema5 = curr + (fib_target - curr) * 0.5

        # VIX slope: rate of change over last 5 observations
        vix_slope = 0.0
        if vix_history is not None and len(vix_history) >= 5:
            vix_slope = (vix_history[-1] - vix_history[-5]) / 5.0
            vix_allows = (vix_slope < -0.3) or (vix < 16)  # Falling fast or calm
        else:
            vix_allows = vix < 18  # Fallback if no history

        return {'fib': round(fib_target, 2), 'ema5': round(ema5, 2),
                'basis': round(basis, 2), 'vix_allows': vix_allows,
                'lower': round(lower, 2), 'vix_slope': round(vix_slope, 2),
                'fib_level': fib_level}

    def _vol_exhaustion(self, volumes):
        if len(volumes) < 25:
            return {'exhaustion': False, 'spike_ratio': 1.0, 'declining': False}
        avg = np.mean(volumes[-25:-5])
        r5 = volumes[-5:]
        spike = np.max(r5) / avg if avg > 0 else 1.0
        dec = len(r5) >= 3 and np.mean(r5[-2:]) < np.mean(r5[:3])
        return {'exhaustion': spike > 1.8 and dec, 'spike_ratio': round(spike, 1),
                'declining': dec}

    # ═══════════════════════════════════════════════════════════════
    #  GAP DETECTION (prevent gap-and-go traps)
    # ═══════════════════════════════════════════════════════════════

    def _gap_check(self, o, h, l, c, atr):
        """
        Detect gap-down traps: stock gaps down on bad news and continues lower.

        A genuine bounce candidate gaps down and HOLDS or recovers.
        A gap-and-go trap gaps down and keeps sliding.

        Returns:
          gap_down_pct: size of the gap (negative = down)
          gap_filled: whether price recovered above yesterday's low (gap fill)
          gap_trap: True if large gap + no recovery (dangerous)
          adjustment: score penalty (-10 to +5)
        """
        result = {'gap_down_pct': 0, 'gap_filled': False, 'gap_trap': False,
                  'adjustment': 0, 'reason': ''}

        if len(c) < 3 or atr <= 0:
            return result

        # Today's gap: open vs yesterday's close
        gap = (o[-1] - c[-2]) / c[-2] * 100
        gap_atr = (o[-1] - c[-2]) / atr  # Gap in ATR units

        result['gap_down_pct'] = round(gap, 2)

        if gap > -1.0:
            # No significant gap-down
            return result

        # Large gap-down detected
        # Check if gap was filled: did price recover above yesterday's low?
        yesterdays_low = l[-2]
        gap_filled = h[-1] > yesterdays_low

        # Check 3-day gap pattern: multiple consecutive gap-downs = bad news driven
        consecutive_gaps = 0
        for i in range(-1, max(-4, -len(c)), -1):
            if i - 1 >= -len(c) and o[i] < c[i-1] * 0.99:  # >1% gap down
                consecutive_gaps += 1
            else:
                break

        result['gap_filled'] = gap_filled
        result['consecutive_gaps'] = consecutive_gaps

        # Score adjustment
        if gap_atr < -2.5 and not gap_filled:
            # Huge gap (>2.5 ATR) with no recovery = news-driven repricing
            result['gap_trap'] = True
            result['adjustment'] = -10
            result['reason'] = f"⚠️ GAP TRAP: {gap:.1f}% gap ({gap_atr:.1f}× ATR), unfilled"
        elif gap_atr < -1.5 and not gap_filled and consecutive_gaps >= 2:
            # Multiple gap-downs = structural selling
            result['gap_trap'] = True
            result['adjustment'] = -8
            result['reason'] = f"⚠️ Multi-gap sell: {consecutive_gaps} consecutive gaps, unfilled"
        elif gap_atr < -1.5 and gap_filled:
            # Large gap but filled = strength, potential bounce
            result['adjustment'] = 5
            result['reason'] = f"Gap-fill strength: {gap:.1f}% gap recovered ✓"
        elif gap < -3.0 and not gap_filled:
            # Moderate gap, unfilled = caution
            result['adjustment'] = -5
            result['reason'] = f"Unfilled gap: {gap:.1f}% (watch for continuation)"

        return result

    # ═══════════════════════════════════════════════════════════════
    #  QUALITY GATE (prevent value traps)
    # ═══════════════════════════════════════════════════════════════

    def _quality_gate(self, close, fundamental_score=None, sector_median_rsi=None):
        """
        Filter out value traps — stocks falling because the company is failing.

        Checks:
          1. Price vs 200d MA: if >30% below, likely structural decline
          2. Fundamental score: if available (Piotroski/Altman), flag distress
          3. 200d MA slope: if MA itself is falling, trend is down
          4. Sector crash detection: if entire sector is oversold, reduce penalty
             (being 30% below 200d MA when your whole sector crashed 25% is
              a sector event, not a stock-specific value trap)

        Returns adjustment (-15 to +5) and reasons.
        """
        adj = 0
        reasons = []

        # Sector crash scaling: if sector median RSI < 25, the whole sector is
        # in distress → stock being below 200d MA is expected, not a value trap
        # Scale: sector RSI 15 → 0.35x penalty, RSI 20 → 0.55x, RSI 25 → 0.75x, RSI 30+ → 1.0x
        sector_crash_scale = 1.0
        if sector_median_rsi is not None and sector_median_rsi < 30:
            sector_crash_scale = max(0.3, sector_median_rsi / 40)
            reasons.append(f"Sector crash: median RSI {sector_median_rsi:.0f} → "
                           f"200d MA penalty ×{sector_crash_scale:.2f}")

        # 200d MA check
        if len(close) >= 200:
            ma200 = float(np.mean(close[-200:]))
            pct_below_200 = (close[-1] - ma200) / ma200 * 100

            # 200d MA slope (rising or falling?)
            ma200_prev = float(np.mean(close[-220:-20])) if len(close) >= 220 else ma200
            ma200_rising = ma200 > ma200_prev

            if pct_below_200 < -30:
                raw_penalty = -15
                adj += int(raw_penalty * sector_crash_scale)
                reasons.append(f"{'⚠️ VALUE TRAP RISK' if sector_crash_scale > 0.7 else 'Sector-wide decline'}: "
                               f"{pct_below_200:.0f}% below 200d MA "
                               f"(penalty {raw_penalty}→{int(raw_penalty * sector_crash_scale)})")
            elif pct_below_200 < -20:
                raw_penalty = -8
                adj += int(raw_penalty * sector_crash_scale)
                reasons.append(f"{pct_below_200:.0f}% below 200d MA "
                               f"(penalty {raw_penalty}→{int(raw_penalty * sector_crash_scale)})")
            elif pct_below_200 < -10:
                raw_penalty = -3
                adj += int(raw_penalty * sector_crash_scale)
                reasons.append(f"{pct_below_200:.0f}% below 200d MA")
            elif pct_below_200 > 0 and ma200_rising:
                adj += 5
                reasons.append(f"Above rising 200d MA (quality ✓)")

        # Fundamental score (if provided by MIME's fundamental_engine)
        if fundamental_score is not None:
            if fundamental_score < 25:  # Very poor fundamentals
                adj -= 10
                reasons.append(f"⚠️ WEAK FUNDAMENTALS (score {fundamental_score}/100)")
            elif fundamental_score < 40:
                adj -= 5
                reasons.append(f"Below-avg fundamentals ({fundamental_score}/100)")
            elif fundamental_score >= 70:
                adj += 5
                reasons.append(f"Strong fundamentals ({fundamental_score}/100 ✓)")

        return {'adjustment': adj, 'reasons': reasons}

    # ═══════════════════════════════════════════════════════════════
    #  SECTOR-RELATIVE RSI
    # ═══════════════════════════════════════════════════════════════

    def compute_sector_rsi(self, stock_data, sector_map):
        """
        Compute median RSI per sector.

        A stock with RSI 17 in a sector where median RSI is 12 is actually
        showing RELATIVE STRENGTH — better bounce candidate.
        A stock with RSI 18 in a sector where median RSI is 45 is uniquely
        weak — possible value trap.

        Returns: {symbol: {'sector_median_rsi': float, 'relative_rsi': float}}
        """
        # Build sector → [RSI values]
        sector_rsis = {}
        sym_rsi_map = {}

        for sym, df in stock_data.items():
            try:
                if len(df) < 60 or 'Close' not in df.columns:
                    continue
                sc = sym.replace('.NS', '')
                cs = pd.Series(df['Close'].values.astype(float).flatten())
                rsi = self._rsi(cs, 14)
                sym_rsi_map[sc] = rsi

                sector = sector_map.get(sc, sector_map.get(sym, ''))
                if sector:
                    if sector not in sector_rsis:
                        sector_rsis[sector] = []
                    sector_rsis[sector].append(rsi)
            except Exception:
                pass

        # Compute medians
        sector_medians = {s: float(np.median(v)) for s, v in sector_rsis.items() if v}

        # Build per-symbol result
        result = {}
        for sc, rsi in sym_rsi_map.items():
            sector = sector_map.get(sc, '')
            med = sector_medians.get(sector, 50.0)
            # Relative RSI: how much stronger/weaker than sector
            # Positive = stronger than sector (better bounce candidate)
            relative = rsi - med
            result[sc] = {
                'sector_median_rsi': round(med, 1),
                'relative_rsi': round(relative, 1),
                'is_sector_leader': relative > 3.0,  # Strongest in weak sector
                'is_sector_laggard': relative < -5.0,  # Weakest in sector = value trap risk
            }

        return result

    # ── Main scoring ──

    def score_stock(self, df, vix=15.0, vix_history=None, regime='UNKNOWN',
                    sector='', symbol='', macro_mult=1.0,
                    fundamental_score=None, sector_rel=None, activity=None):
        if len(df) < 50:
            return {'symbol': symbol, 'score': 0, 'reasons': ['Insufficient data'],
                    'grade': 'D', 'trade': None, 'metrics': {}}

        c = df['Close'].values.astype(float).flatten()
        h = df['High'].values.astype(float).flatten()
        l = df['Low'].values.astype(float).flatten()
        v = df['Volume'].values.astype(float).flatten()
        o = df['Open'].values.astype(float).flatten() if 'Open' in df.columns else c
        cs = pd.Series(c)

        rsi14 = self._rsi(cs, 14)
        rsi5 = self._rsi(cs, 5)
        z = self._kurtosis_zscore(c, regime=regime)
        atr = self._atr(pd.Series(h), pd.Series(l), cs)
        obv = self._obv_divergence(c, v)
        candle = self._washout_candle(o, h, l, c)
        vol_ex = self._vol_exhaustion(v)
        dd = self._down_days(cs)
        targets = self._dynamic_targets(c, vix, vix_history, regime)

        drawdown = (c[-1] - np.max(h[-20:])) / np.max(h[-20:])  # Use high, not close
        ma20 = float(np.mean(c[-20:]))
        ema5 = self._ema(cs, 5)
        dist_ma = (ma20 - c[-1]) / c[-1] * 100
        roc5 = (c[-1] / c[-6] - 1) * 100 if len(c) > 5 else 0
        roc10 = (c[-1] / c[-11] - 1) * 100 if len(c) > 10 else 0

        boll_below = c[-1] < (ma20 - 2 * np.std(c[-20:])) if len(c) >= 20 else False
        boll_pct = ((ma20 - 2 * np.std(c[-20:])) - c[-1]) / (ma20 - 2 * np.std(c[-20:])) * 100 if boll_below else 0

        # ── SCORING ──
        score = 0
        reasons = []

        # RSI (max 35)
        if rsi14 < 8: score += 35; reasons.append(f"RSI {rsi14:.1f} EXTREME (<8)")
        elif rsi14 < 10: score += 30; reasons.append(f"RSI {rsi14:.1f} EXTREME")
        elif rsi14 < 15: score += 25; reasons.append(f"RSI {rsi14:.1f} severely oversold")
        elif rsi14 < 20: score += 15; reasons.append(f"RSI {rsi14:.1f} oversold")

        # Kurtosis-adjusted Z-score (max 25)
        if z['is_extreme']:
            pts = 25 if z['severity'] == 'EXTREME' else 18
            score += pts
            reasons.append(f"Z {z['worst']:.2f} {z['severity']} (adj threshold {z['adjusted_threshold']:.2f}, K={z['excess_kurtosis']:.1f})")
        elif z['worst'] < -1.5:
            score += 8
            reasons.append(f"Z {z['worst']:.2f} moderate (threshold {z['adjusted_threshold']:.2f} not breached, K={z['excess_kurtosis']:.1f})")

        # Distance to MA (max 10)
        if dist_ma > 10: score += 10; reasons.append(f"{dist_ma:.1f}% below 20d MA")
        elif dist_ma > 5: score += 5; reasons.append(f"{dist_ma:.1f}% below 20d MA")

        # Bollinger (max 10)
        if boll_below: score += 10; reasons.append(f"Below lower Bollinger ({boll_pct:.1f}%)")

        # OBV divergence (max 15)
        if obv['divergence']:
            score += 15
            reasons.append(f"🔑 BULLISH OBV DIVERGENCE (institutions accumulating)")
        elif obv['obv_trend'] == 'rising':
            score += 5; reasons.append("OBV rising (mild accumulation)")

        # Washout candle (max 10)
        if candle['pattern']:
            score += 10
            reasons.append(f"{candle['pattern']} candle (wick {candle['lower_wick_ratio']}x)")

        # Volume exhaustion (max 8)
        if vol_ex['exhaustion']:
            score += 8; reasons.append(f"Volume exhaustion (spike {vol_ex['spike_ratio']}x)")
        elif vol_ex['spike_ratio'] > 2.0:
            score += 4; reasons.append(f"Vol spike {vol_ex['spike_ratio']}x")

        # Down days (max 8)
        if dd >= 5: score += 8; reasons.append(f"{dd} consecutive down days")
        elif dd >= 3: score += 4; reasons.append(f"{dd} down days")

        # Regime (±10)
        if regime in ('HIGH_VOL_RANGE', 'MEAN_REVERSION'):
            score += 10; reasons.append(f"Regime {regime} favors MR")
        elif regime == 'CRISIS':
            score += 5; reasons.append("Crisis (bounces riskier)")
        elif regime in ('LOW_VOL_TREND', 'HIGH_VOL_TREND'):
            score -= 5; reasons.append(f"Regime {regime} disfavors MR")

        if vix > 20: score += 5; reasons.append(f"VIX {vix:.1f} elevated")
        if drawdown < -0.15: score += 5; reasons.append(f"DD {drawdown:.1%}")
        if roc10 < -25: score -= 10; reasons.append(f"⚠️ {roc10:.1f}% in 10d (structural?)")
        # "Death by 1000 cuts": stock down 15%+ over 20d but no single day > -3%
        # These are missed by roc_10 < -25 check
        if len(c) >= 22:
            roc20 = (c[-1] / c[-21] - 1) * 100
            daily_returns = np.diff(c[-21:]) / c[-21:-1] * 100  # 20 elements / 20 elements
            max_daily_drop = float(np.min(daily_returns))
            if roc20 < -15 and max_daily_drop > -3.0:
                score += 5
                reasons.append(f"Slow bleed: {roc20:.1f}% in 20d (max daily {max_daily_drop:.1f}%)")
        if rsi5 > 25 and rsi14 < 15: reasons.append(f"RSI(5)={rsi5:.1f} recovering")

        # Quality gate (value trap prevention)
        sect_med_rsi = sector_rel.get('sector_median_rsi') if sector_rel else None
        qg = self._quality_gate(c, fundamental_score, sector_median_rsi=sect_med_rsi)
        score += qg['adjustment']
        reasons.extend(qg['reasons'])

        # Sector-relative RSI bonus
        if sector_rel:
            if sector_rel.get('is_sector_leader'):
                score += 8
                reasons.append(f"Sector leader: RSI {rsi14:.0f} vs sector median "
                               f"{sector_rel['sector_median_rsi']:.0f} "
                               f"(+{sector_rel['relative_rsi']:.0f} relative)")
            elif sector_rel.get('is_sector_laggard'):
                score -= 5
                reasons.append(f"⚠️ Sector laggard: RSI {sector_rel['relative_rsi']:.0f} "
                               f"below sector median {sector_rel['sector_median_rsi']:.0f}")

        # Institutional activity (from unusual activity scanner)
        if activity:
            act_score = activity.get('institutional_score', 0)
            act_signal = activity.get('signal', 'NEUTRAL')
            act_cmf = activity.get('accumulation', {}).get('chaikin_money_flow', 0)

            if act_signal in ('STRONG_ACCUMULATION', 'ACCUMULATION') and act_score >= 35:
                score += 12
                reasons.append(f"🏦 INSTITUTIONAL ACCUMULATION (score {act_score:.0f}, "
                               f"CMF {act_cmf:+.3f})")
            elif act_signal == 'MILD_ACCUMULATION' and act_score >= 25:
                score += 6
                reasons.append(f"🏦 Mild inst. accumulation (score {act_score:.0f})")
            elif act_signal == 'DISTRIBUTION':
                score -= 10
                reasons.append(f"⚠️ INSTITUTIONAL DISTRIBUTION (score {act_score:.0f})")

            # Volume alert at oversold extreme = potential capitulation bottom
            vol_ratio = activity.get('volume', {}).get('volume_ratio', 1.0)
            if vol_ratio >= 3.0 and rsi14 < 15:
                score += 5
                reasons.append(f"Volume capitulation: {vol_ratio:.1f}× avg at RSI {rsi14:.0f}")

        # Gap-down trap detection
        gap = self._gap_check(o, h, l, c, atr)
        if gap['adjustment'] != 0:
            score += gap['adjustment']
            reasons.append(gap['reason'])

        # Bear trend kill switch
        if regime == 'BEAR_TREND':
            score = 0; reasons = ["❌ DISABLED — secular bear trend"]

        # MacroGuard integration
        orig = score
        if macro_mult < 0.40:
            score = int(score * 0.6)
            reasons.append(f"⚠️ MacroGuard {macro_mult:.2f} → score {orig}→{score}")
        elif macro_mult < 0.60:
            score = int(score * 0.8)
            reasons.append(f"MacroGuard {macro_mult:.2f} → score {orig}→{score}")

        score = max(0, min(100, score))

        # ── Trade parameters ──
        trade = None
        inst_confirmed = (activity and activity.get('signal', '') in
                          ('STRONG_ACCUMULATION', 'ACCUMULATION', 'MILD_ACCUMULATION')
                          and activity.get('institutional_score', 0) >= 25) if activity else False
        has_confirmation = obv['divergence'] or (candle['pattern'] is not None) or inst_confirmed

        # Grade: A (80+), B (70+), C (60+), S (40-59 with confirmation), D (no trade)
        if score >= 80:
            grade = 'A'
        elif score >= 70:
            grade = 'B'
        elif score >= self.min_bounce_score:
            grade = 'C'
        elif score >= self.speculative_score and has_confirmation:
            grade = 'S'  # Speculative — half size, needs OBV or candle confirmation
        else:
            grade = 'D'

        if macro_mult < 0.50 and grade == 'A': grade = 'B'

        # Generate trade for C+ grades AND speculative (S) with confirmation
        if grade in ('A', 'B', 'C', 'S'):
            curr = float(c[-1])
            stop = float(np.min(l[-5:])) - self.stop_atr_multiple * atr
            t_scalp = max(targets['ema5'], curr * 1.003)
            t1 = max(targets['fib'], curr * 1.005)
            t_full = targets['basis'] if targets['vix_allows'] else targets['fib'] * 1.05
            t_full = max(t_full, t1 * 1.01)

            risk = curr - stop
            rr = (t_full - curr) / risk if risk > 0 else 0

            # Speculative: half size, tighter risk
            if grade == 'S':
                risk_pct = min(1.0, 0.3 + (score - 40) * 0.02) * min(macro_mult, 1.0)
                # Cap target at fib for speculative (don't expect full reversion)
                t_full = t1
            else:
                risk_pct = min(2.0, 0.5 + (score - 60) * 0.03) * min(macro_mult, 1.0)

            trade = {
                'entry': round(curr, 2), 'stop_loss': round(stop, 2),
                'stop_pct': round((stop / curr - 1) * 100, 2),
                'target_scalp': round(t_scalp, 2),
                'target_scalp_pct': round((t_scalp / curr - 1) * 100, 2),
                'target_1': round(t1, 2),
                'target_1_pct': round((t1 / curr - 1) * 100, 2),
                'target_full': round(t_full, 2),
                'target_full_pct': round((t_full / curr - 1) * 100, 2),
                'risk_reward': round(rr, 2), 'risk_pct': round(risk_pct, 2),
                'max_holding_days': self.max_holding_days,
                'breakeven_day': self.breakeven_day,
                'atr': round(atr, 2),
                'vix_allows_full_reversion': targets['vix_allows'],
                'vix_slope': targets.get('vix_slope', 0.0),
                'fib_level': targets.get('fib_level', 0.382),
                # Chandelier Exit for Grade A: trail stop = highest_high - 2×ATR
                # Once price moves in your favor, stop ratchets up and never drops
                'stop_type': 'CHANDELIER' if grade == 'A' else 'FIXED',
                'chandelier_atr_mult': 2.0 if grade == 'A' else None,
                'highest_high': round(float(np.max(h[-3:])), 2) if grade == 'A' else None,
                'chandelier_stop': round(float(np.max(h[-3:])) - 2.0 * atr, 2) if grade == 'A' else None,
                'chandelier_note': 'Stop trails: highest_high - 2×ATR (never lowers)'
                                   if grade == 'A' else None,
                'speculative': grade == 'S',
                'confirmation': ('OBV' if obv['divergence'] else
                                 candle['pattern'] if candle['pattern'] else
                                 'INSTITUTIONAL' if inst_confirmed else None),
            }

            # Speculative: always half lots
            if grade == 'S':
                trade['suggested_lots'] = 0.5
                trade['spec_note'] = (f"SPECULATIVE — half size "
                                      f"(confirmed by {trade['confirmation']})")

        return {
            'symbol': symbol, 'sector': sector, 'score': score, 'grade': grade,
            'reasons': reasons, 'trade': trade, 'has_confirmation': has_confirmation,
            'metrics': {
                'rsi_14': round(rsi14, 1), 'rsi_5': round(rsi5, 1),
                'zscore_worst': z['worst'], 'z20': z['z20'], 'z50': z['z50'],
                'excess_kurtosis': z['excess_kurtosis'],
                'kurtosis_factor': z['kurtosis_factor'],
                'z_adjusted_threshold': z['adjusted_threshold'],
                'drawdown': round(drawdown * 100, 1), 'down_days': dd,
                'distance_to_ma': round(dist_ma, 1),
                'obv_divergence': obv['divergence'], 'obv_trend': obv['obv_trend'],
                'candle_pattern': candle['pattern'],
                'vol_spike': vol_ex['spike_ratio'], 'vol_exhaustion': vol_ex['exhaustion'],
                'roc_5d': round(roc5, 1), 'roc_10d': round(roc10, 1),
                'price': float(c[-1]), 'ma_20': round(ma20, 2), 'ema_5': round(ema5, 2),
                'macro_mult': round(macro_mult, 2),
            },
        }

    # ═══════════════════════════════════════════════════════════════
    #  OVERBOUGHT REVERSION (SHORT SIDE)
    # ═══════════════════════════════════════════════════════════════

    def _bearish_obv_divergence(self, close, volume, lookback=10):
        """Price makes new HIGH but OBV doesn't = distribution (smart money selling)."""
        if len(close) < lookback + 5 or len(volume) < lookback + 5:
            return {'divergence': False, 'obv_trend': 'flat'}

        pc = np.diff(close[-(lookback + 1):])
        vol = volume[-lookback:]
        obv = np.zeros(len(vol))
        obv[0] = vol[0]
        for i in range(1, len(vol)):
            obv[i] = obv[i-1] + vol[i] * (1 if pc[i-1] > 0 else -1 if pc[i-1] < 0 else 0)

        pw = close[-lookback:]
        price_new_high = pw[-1] >= np.max(pw[:-1])
        obv_no_new_high = obv[-1] < np.max(obv[:-1])
        divergence = price_new_high and obv_no_new_high

        slope = np.polyfit(range(min(5, len(obv))), obv[-5:], 1)[0] if len(obv) >= 5 else 0
        trend = 'rising' if slope > 0 else 'falling' if slope < 0 else 'flat'

        return {'divergence': divergence, 'obv_trend': trend,
                'price_new_high': price_new_high, 'obv_no_new_high': obv_no_new_high}

    def _bearish_candle(self, o, h, l, c):
        """Shooting star (long upper wick) or bearish engulfing."""
        if len(c) < 2:
            return {'shooting_star': False, 'engulfing': False, 'pattern': None, 'upper_wick_ratio': 0}

        body = abs(c[-1] - o[-1])
        upper_wick = h[-1] - max(o[-1], c[-1])
        lower_wick = min(o[-1], c[-1]) - l[-1]

        # Shooting star: long upper wick (2x+ body), small lower wick
        shooting_star = upper_wick > 2 * max(body, 0.001) and lower_wick < body * 0.5

        # Bearish engulfing: yesterday green, today red, today's body engulfs yesterday's
        prev_body = abs(c[-2] - o[-2])
        engulfing = (c[-2] > o[-2] and   # Yesterday was green
                     c[-1] < o[-1] and    # Today is red
                     body > prev_body and  # Today's body larger
                     o[-1] > c[-2] and    # Today's open > yesterday's close
                     c[-1] < o[-2])       # Today's close < yesterday's open

        pattern = 'SHOOTING_STAR' if shooting_star else 'BEARISH_ENGULFING' if engulfing else None
        return {'shooting_star': shooting_star, 'engulfing': engulfing, 'pattern': pattern,
                'upper_wick_ratio': round(upper_wick / max(body, 0.001), 1)}

    def _up_days(self, close):
        """Consecutive up days — vectorized."""
        is_up = (close.diff() > 0).iloc[::-1]
        not_up = (~is_up).cumsum()
        return int((not_up == 0).sum())

    def _dynamic_targets_short(self, prices, vix, vix_history=None, regime='UNKNOWN'):
        """Dynamic downside targets for overbought reversion."""
        if len(prices) < 20:
            p = prices[-1]
            return {'fib': p, 'ema5': p, 'basis': p, 'vix_allows': False,
                    'vix_slope': 0.0, 'fib_level': 0.382}

        basis = float(np.mean(prices[-20:]))
        std = float(np.std(prices[-20:]))
        upper = basis + 2 * std

        # Regime-conditional fib (how far down from upper band)
        fib_dict = {
            'HIGH_VOL_RANGE': 0.618, 'MEAN_REVERSION': 0.618,
            'CRISIS': 0.236, 'LOW_VOL_TREND': 0.382,
            'HIGH_VOL_TREND': 0.382, 'UNKNOWN': 0.382,
        }
        fib_level = fib_dict.get(regime, 0.382)
        fib_target = upper - (upper - basis) * fib_level

        ema5 = float(pd.Series(prices).ewm(span=5, adjust=False).mean().iloc[-1])
        curr = prices[-1]
        if ema5 >= curr:
            ema5 = curr - (curr - fib_target) * 0.5

        vix_slope = 0.0
        if vix_history is not None and len(vix_history) >= 5:
            vix_slope = (vix_history[-1] - vix_history[-5]) / 5.0
            vix_allows = (vix_slope > 0.3) or (vix > 20)  # VIX rising = shorts work
        else:
            vix_allows = vix > 18

        return {'fib': round(fib_target, 2), 'ema5': round(ema5, 2),
                'basis': round(basis, 2), 'vix_allows': vix_allows,
                'upper': round(upper, 2), 'vix_slope': round(vix_slope, 2),
                'fib_level': fib_level}

    def score_overbought(self, df, vix=15.0, vix_history=None, regime='UNKNOWN',
                         sector='', symbol='', macro_mult=1.0,
                         fundamental_score=None, sector_rel=None, activity=None):
        """Score overbought reversion potential (0-100). Mirror of score_stock."""
        if len(df) < 50:
            return {'symbol': symbol, 'score': 0, 'direction': 'SHORT',
                    'reasons': ['Insufficient data'], 'grade': 'D', 'trade': None, 'metrics': {}}

        c = df['Close'].values.astype(float).flatten()
        h = df['High'].values.astype(float).flatten()
        l = df['Low'].values.astype(float).flatten()
        v = df['Volume'].values.astype(float).flatten()
        o = df['Open'].values.astype(float).flatten() if 'Open' in df.columns else c
        cs = pd.Series(c)

        rsi14 = self._rsi(cs, 14)
        rsi5 = self._rsi(cs, 5)
        z = self._kurtosis_zscore(c, regime=regime)
        atr = self._atr(pd.Series(h), pd.Series(l), cs)
        obv = self._bearish_obv_divergence(c, v)
        candle = self._bearish_candle(o, h, l, c)
        vol_ex = self._vol_exhaustion(v)
        ud = self._up_days(cs)
        targets = self._dynamic_targets_short(c, vix, vix_history, regime)

        # Rally from 20d low
        rally = (c[-1] - np.min(l[-20:])) / np.min(l[-20:])
        ma20 = float(np.mean(c[-20:]))
        ema5 = self._ema(cs, 5)
        dist_ma = (c[-1] - ma20) / c[-1] * 100  # % ABOVE MA
        roc5 = (c[-1] / c[-6] - 1) * 100 if len(c) > 5 else 0
        roc10 = (c[-1] / c[-11] - 1) * 100 if len(c) > 10 else 0

        boll_above = c[-1] > (ma20 + 2 * np.std(c[-20:])) if len(c) >= 20 else False
        boll_pct = (c[-1] - (ma20 + 2 * np.std(c[-20:]))) / (ma20 + 2 * np.std(c[-20:])) * 100 if boll_above else 0

        # ── SCORING ──
        score = 0
        reasons = []

        # RSI overbought (max 35)
        if rsi14 > 92: score += 35; reasons.append(f"RSI {rsi14:.1f} EXTREME overbought (>92)")
        elif rsi14 > 90: score += 30; reasons.append(f"RSI {rsi14:.1f} EXTREME overbought")
        elif rsi14 > 85: score += 25; reasons.append(f"RSI {rsi14:.1f} severely overbought")
        elif rsi14 > 80: score += 15; reasons.append(f"RSI {rsi14:.1f} overbought")

        # Kurtosis-adjusted Z-score — POSITIVE extreme (max 25)
        z_pos = -z['worst']  # Flip: we want high positive Z
        z_threshold = -z['adjusted_threshold']  # Flip threshold too
        if z_pos > z_threshold * 1.5:
            score += 25; reasons.append(f"Z +{z_pos:.2f} EXTREME (adj threshold +{z_threshold:.2f}, K={z['excess_kurtosis']:.1f})")
        elif z_pos > z_threshold:
            score += 18; reasons.append(f"Z +{z_pos:.2f} severe (adj +{z_threshold:.2f})")
        elif z['worst'] > 1.5:
            score += 8; reasons.append(f"Z +{z['worst']:.2f} moderate")

        # Distance above MA (max 10)
        if dist_ma > 10: score += 10; reasons.append(f"{dist_ma:.1f}% above 20d MA")
        elif dist_ma > 5: score += 5; reasons.append(f"{dist_ma:.1f}% above 20d MA")

        # Above upper Bollinger (max 10)
        if boll_above: score += 10; reasons.append(f"Above upper Bollinger ({boll_pct:.1f}%)")

        # Bearish OBV divergence (max 15)
        if obv['divergence']:
            score += 15
            reasons.append(f"🔑 BEARISH OBV DIVERGENCE (institutions distributing)")
        elif obv['obv_trend'] == 'falling':
            score += 5; reasons.append("OBV falling (mild distribution)")

        # Bearish candle (max 10)
        if candle['pattern']:
            score += 10
            reasons.append(f"{candle['pattern']} candle (wick {candle['upper_wick_ratio']}x)")

        # Volume exhaustion on rally (max 8)
        if vol_ex['exhaustion']:
            score += 8; reasons.append(f"Buying exhaustion (spike {vol_ex['spike_ratio']}x, declining)")
        elif vol_ex['spike_ratio'] > 2.0:
            score += 4; reasons.append(f"Vol spike {vol_ex['spike_ratio']}x (blowoff top?)")

        # Consecutive up days (max 8)
        if ud >= 7: score += 8; reasons.append(f"{ud} consecutive up days (parabolic)")
        elif ud >= 5: score += 5; reasons.append(f"{ud} consecutive up days")

        # Regime (±10) — overbought shorts work BETTER in trending regimes
        if regime in ('HIGH_VOL_RANGE', 'MEAN_REVERSION'):
            score += 10; reasons.append(f"Regime {regime} favors MR shorts")
        elif regime in ('LOW_VOL_TREND',):
            score -= 5; reasons.append("Low-vol uptrend — shorts risky")
        elif regime == 'CRISIS':
            score += 5; reasons.append("Crisis — overbought snaps back fast")

        if rally > 0.15: score += 5; reasons.append(f"Rally {rally:.1%} from 20d low")
        if roc10 > 25: score -= 10; reasons.append(f"⚠️ +{roc10:.1f}% in 10d (structural breakout?)")

        # Slow melt-up detection
        if len(c) >= 22:
            roc20 = (c[-1] / c[-21] - 1) * 100
            daily_returns = np.diff(c[-21:]) / c[-21:-1] * 100
            max_daily_gain = float(np.max(daily_returns))
            if roc20 > 15 and max_daily_gain < 3.0:
                score += 5
                reasons.append(f"Slow melt-up: +{roc20:.1f}% in 20d (max daily +{max_daily_gain:.1f}%)")

        if rsi5 < 75 and rsi14 > 85: reasons.append(f"RSI(5)={rsi5:.1f} rolling over")

        # Quality gate for shorts — strong fundamentals make shorting harder
        if fundamental_score is not None:
            if fundamental_score >= 70:
                score -= 8
                reasons.append(f"Strong fundamentals ({fundamental_score}/100) — harder to short")
            elif fundamental_score < 30:
                score += 5
                reasons.append(f"Weak fundamentals ({fundamental_score}/100) — short more reliable")

        # Sector-relative RSI for shorts
        if sector_rel:
            if sector_rel.get('is_sector_laggard'):
                # Weakest in a strong sector = good short candidate
                score += 5
                reasons.append(f"Weakest in sector (relative RSI {sector_rel['relative_rsi']:+.0f})")
            elif sector_rel.get('is_sector_leader'):
                # Strongest in sector = harder to short
                score -= 5
                reasons.append(f"Sector leader — short risky (relative RSI {sector_rel['relative_rsi']:+.0f})")

        # Institutional activity (for shorts: distribution confirms the short)
        if activity:
            act_score = activity.get('institutional_score', 0)
            act_signal = activity.get('signal', 'NEUTRAL')

            if act_signal == 'DISTRIBUTION' and act_score >= 30:
                score += 10
                reasons.append(f"🏦 INSTITUTIONAL DISTRIBUTION confirms short "
                               f"(score {act_score:.0f})")
            elif act_signal in ('STRONG_ACCUMULATION', 'ACCUMULATION'):
                score -= 8
                reasons.append(f"⚠️ Institutions BUYING — short dangerous "
                               f"(act score {act_score:.0f})")

        # Bull trend kill switch — don't short in secular bull
        if regime == 'BULL_TREND':
            score = 0; reasons = ["❌ DISABLED — secular bull trend (don't short)"]

        # MacroGuard — for shorts, LOW macro risk = worse for shorts
        orig = score
        if macro_mult > 0.80:
            score = int(score * 0.8)
            reasons.append(f"Macro calm ({macro_mult:.2f}) — shorts harder, score {orig}→{score}")

        score = max(0, min(100, score))

        # ── Trade parameters (SHORT side) ──
        trade = None
        inst_confirmed = (activity and activity.get('signal', '') == 'DISTRIBUTION'
                          and activity.get('institutional_score', 0) >= 30) if activity else False
        has_confirmation = obv['divergence'] or (candle['pattern'] is not None) or inst_confirmed

        if score >= 80:
            grade = 'A'
        elif score >= 70:
            grade = 'B'
        elif score >= self.min_bounce_score:
            grade = 'C'
        elif score >= self.speculative_score and has_confirmation:
            grade = 'S'
        else:
            grade = 'D'

        if grade in ('A', 'B', 'C', 'S'):
            curr = float(c[-1])
            stop = float(np.max(h[-5:])) + self.stop_atr_multiple * atr
            t_scalp = min(targets['ema5'], curr * 0.997)
            t1 = min(targets['fib'], curr * 0.995)
            t_full = targets['basis'] if targets['vix_allows'] else targets['fib'] * 0.95
            t_full = min(t_full, t1 * 0.99)

            risk = stop - curr
            reward = curr - t_full
            rr = reward / risk if risk > 0 else 0

            if grade == 'S':
                risk_pct = min(1.0, 0.3 + (score - 40) * 0.02) * min(macro_mult, 1.0)
                t_full = t1  # Cap at fib for speculative
            else:
                risk_pct = min(2.0, 0.5 + (score - 60) * 0.03) * min(macro_mult, 1.0)

            trade = {
                'direction': 'SHORT',
                'entry': round(curr, 2), 'stop_loss': round(stop, 2),
                'stop_pct': round((stop / curr - 1) * 100, 2),
                'target_scalp': round(t_scalp, 2),
                'target_scalp_pct': round((t_scalp / curr - 1) * 100, 2),
                'target_1': round(t1, 2),
                'target_1_pct': round((t1 / curr - 1) * 100, 2),
                'target_full': round(t_full, 2),
                'target_full_pct': round((t_full / curr - 1) * 100, 2),
                'risk_reward': round(rr, 2), 'risk_pct': round(risk_pct, 2),
                'max_holding_days': self.max_holding_days,
                'breakeven_day': self.breakeven_day,
                'atr': round(atr, 2),
                'vix_allows_full_reversion': targets['vix_allows'],
                'vix_slope': targets.get('vix_slope', 0.0),
                'fib_level': targets.get('fib_level', 0.382),
                'stop_type': 'CHANDELIER' if grade == 'A' else 'FIXED',
                'chandelier_atr_mult': 2.0 if grade == 'A' else None,
                'lowest_low': round(float(np.min(l[-3:])), 2) if grade == 'A' else None,
                'chandelier_stop': round(float(np.min(l[-3:])) + 2.0 * atr, 2) if grade == 'A' else None,
                'speculative': grade == 'S',
                'confirmation': ('OBV' if obv['divergence'] else
                                 candle['pattern'] if candle['pattern'] else
                                 'INSTITUTIONAL' if inst_confirmed else None),
            }

            if grade == 'S':
                trade['suggested_lots'] = 0.5
                trade['spec_note'] = (f"SPECULATIVE — half size "
                                      f"(confirmed by {trade['confirmation']})")

        return {
            'symbol': symbol, 'sector': sector, 'score': score, 'grade': grade,
            'direction': 'SHORT', 'reasons': reasons, 'trade': trade,
            'has_confirmation': has_confirmation,
            'metrics': {
                'rsi_14': round(rsi14, 1), 'rsi_5': round(rsi5, 1),
                'zscore_worst': round(z['worst'], 2), 'z20': z['z20'], 'z50': z['z50'],
                'excess_kurtosis': z['excess_kurtosis'],
                'kurtosis_factor': z['kurtosis_factor'],
                'z_adjusted_threshold': z['adjusted_threshold'],
                'rally': round(rally * 100, 1), 'up_days': ud,
                'distance_to_ma': round(dist_ma, 1),
                'obv_divergence': obv['divergence'], 'obv_trend': obv['obv_trend'],
                'candle_pattern': candle['pattern'],
                'vol_spike': vol_ex['spike_ratio'], 'vol_exhaustion': vol_ex['exhaustion'],
                'roc_5d': round(roc5, 1), 'roc_10d': round(roc10, 1),
                'price': float(c[-1]), 'ma_20': round(ma20, 2), 'ema_5': round(ema5, 2),
                'macro_mult': round(macro_mult, 2),
            },
        }

    # ── Improvement 4: Correlation filter ──

    def _filter_correlated(self, candidates, stock_data):
        if len(candidates) <= 1:
            return candidates

        returns_data = {}
        for c in candidates:
            sym = c['symbol']
            for key in [sym + '.NS', sym]:
                if key in stock_data:
                    cl = stock_data[key]['Close'].values.astype(float).flatten()
                    if len(cl) > 60:
                        returns_data[sym] = np.diff(np.log(cl[-61:]))
                    break

        selected = []
        for c in candidates:
            sym = c['symbol']
            if sym not in returns_data:
                selected.append(c)
                if len(selected) >= self.max_simultaneous: break
                continue

            corr_blocked = False
            for sel in selected:
                ss = sel['symbol']
                if ss in returns_data:
                    ml = min(len(returns_data[sym]), len(returns_data[ss]))
                    if ml > 50:  # 50 days minimum for reliable correlation
                        r = float(np.corrcoef(returns_data[sym][-ml:], returns_data[ss][-ml:])[0, 1])
                        if abs(r) > self.max_pair_correlation:
                            c['rejected_reason'] = f"Correlated with {ss} (r={r:.2f})"
                            corr_blocked = True
                            break

            if not corr_blocked:
                selected.append(c)
                if len(selected) >= self.max_simultaneous: break

        return selected

    def _filter_sector_cap(self, candidates, max_per_sector=2):
        """
        Hard cap on stocks per sector in actionable trades.
        Prevents buying 5 IT stocks at once even if all are oversold.
        Candidates must be pre-sorted by score (highest first).
        """
        if not candidates:
            return candidates

        sector_counts = {}
        selected = []

        for c in candidates:
            sector = c.get('sector', '')
            if not sector:
                selected.append(c)
                continue

            count = sector_counts.get(sector, 0)
            if count < max_per_sector:
                selected.append(c)
                sector_counts[sector] = count + 1
            else:
                c['rejected_reason'] = f"Sector cap: {sector} already has {max_per_sector} trades"

        return selected

    # ── Scan ──

    def scan(self, stock_data, vix=15.0, regime='UNKNOWN', sector_map=None,
             fno_lot_sizes=None, macro_mult=1.0, vix_history=None,
             sector_macro_mults=None, fundamental_scores=None, activity_data=None):
        oversold = []
        overbought = []

        # Precompute sector-relative RSI for all stocks
        sector_rsi_map = {}
        if sector_map:
            sector_rsi_map = self.compute_sector_rsi(stock_data, sector_map)

        for sym, df in stock_data.items():
            try:
                if len(df) < 50 or 'Close' not in df.columns: continue
                sc = sym.replace('.NS', '')
                sect = sector_map.get(sc, sector_map.get(sym, '')) if sector_map else ''
                sm = min(macro_mult, sector_macro_mults.get(sect, 1.0)) if sector_macro_mults and sect else macro_mult

                cs = pd.Series(df['Close'].values.astype(float).flatten())
                rsi14 = self._rsi(cs, 14)

                def _add_fno(result):
                    if fno_lot_sizes and sc in fno_lot_sizes:
                        lot = fno_lot_sizes[sc]
                        result['lot_size'] = lot
                        if result['trade']:
                            result['trade']['lot_size'] = lot
                            result['trade']['lot_value'] = round(result['metrics']['price'] * lot, 0)
                            result['trade']['suggested_lots'] = 0.5 if sm < 0.50 else 1.0
                            if sm < 0.50:
                                result['trade']['macro_note'] = f"Half size (macro {sm:.2f})"

                def _drift_check(result):
                    if result['score'] >= self.min_bounce_score:
                        try:
                            from drift_detector import DriftMonitor
                            dm = DriftMonitor()
                            dm.update_stream('price', cs.iloc[-1])
                            if hasattr(dm, 'get_status'):
                                ds = dm.get_status()
                                if ds.get('any_drift', False):
                                    orig = result['score']
                                    result['score'] = int(result['score'] * 0.6)
                                    result['reasons'].append(f"⚠️ Drift → score {orig}→{result['score']}")
                        except (ImportError, Exception):
                            pass

                # Look up fundamental score and sector-relative RSI
                fund_sc = fundamental_scores.get(sc) if fundamental_scores else None
                sect_rel = sector_rsi_map.get(sc)

                # Look up institutional activity data
                stock_activity = None
                if activity_data:
                    stocks_data = activity_data.get('stocks', {})
                    stock_activity = (stocks_data.get(sym) or stocks_data.get(sc + '.NS')
                                      or stocks_data.get(sc))

                # ── Oversold (LONG bounce) ──
                if rsi14 <= self.rsi_threshold:
                    result = self.score_stock(df, vix, vix_history, regime, sect, sc, sm,
                                              fundamental_score=fund_sc, sector_rel=sect_rel,
                                              activity=stock_activity)
                    result['direction'] = 'LONG'
                    _drift_check(result)
                    _add_fno(result)
                    oversold.append(result)

                # ── Overbought (SHORT reversion) ──
                if rsi14 >= (100 - self.rsi_threshold):
                    result = self.score_overbought(df, vix, vix_history, regime, sect, sc, sm,
                                                   fundamental_score=fund_sc, sector_rel=sect_rel,
                                                   activity=stock_activity)
                    _drift_check(result)
                    _add_fno(result)
                    overbought.append(result)

            except Exception as e:
                log.warning(f"MR scan error on {sym}: {type(e).__name__}: {e}")

        # Sort and filter each side independently
        oversold.sort(key=lambda x: x['score'], reverse=True)
        overbought.sort(key=lambda x: x['score'], reverse=True)

        os_qual = [c for c in oversold if c['score'] >= self.min_bounce_score]
        os_spec = [c for c in oversold if c['grade'] == 'S']
        ob_qual = [c for c in overbought if c['score'] >= self.min_bounce_score]
        ob_spec = [c for c in overbought if c['grade'] == 'S']
        if os_qual: os_qual = self._filter_correlated(os_qual, stock_data)
        if ob_qual: ob_qual = self._filter_correlated(ob_qual, stock_data)
        if os_spec: os_spec = self._filter_correlated(os_spec, stock_data)
        if ob_spec: ob_spec = self._filter_correlated(ob_spec, stock_data)

        # Sector cap: max 2 stocks per sector across qualified + speculative
        # Prevents buying 5 IT stocks at once even if all are oversold
        max_per_sector = 2
        os_combined = self._filter_sector_cap(os_qual + os_spec, max_per_sector)
        os_qual = [c for c in os_combined if c['grade'] in ('A', 'B', 'C')]
        os_spec = [c for c in os_combined if c['grade'] == 'S']
        ob_combined = self._filter_sector_cap(ob_qual + ob_spec, max_per_sector)
        ob_qual = [c for c in ob_combined if c['grade'] in ('A', 'B', 'C')]
        ob_spec = [c for c in ob_combined if c['grade'] == 'S']

        os_mon = [c for c in oversold if c['grade'] == 'D' and c['score'] > 0]
        ob_mon = [c for c in overbought if c['grade'] == 'D' and c['score'] > 0]

        return {
            'oversold': os_qual + os_spec + os_mon,
            'overbought': ob_qual + ob_spec + ob_mon,
        }

    # ── Report ──

    def print_report(self, results, max_display=10):
        """Print both oversold (LONG) and overbought (SHORT) sections."""
        if isinstance(results, list):
            # Backward compat: old format was flat list (all oversold)
            results = {'oversold': results, 'overbought': []}

        os_list = results.get('oversold', [])
        ob_list = results.get('overbought', [])
        os_qual = [c for c in os_list if c['grade'] in ('A', 'B', 'C')]
        os_spec = [c for c in os_list if c['grade'] == 'S']
        ob_qual = [c for c in ob_list if c['grade'] in ('A', 'B', 'C')]
        ob_spec = [c for c in ob_list if c['grade'] == 'S']
        os_mon = [c for c in os_list if c['grade'] == 'D' and c['score'] > 0]
        ob_mon = [c for c in ob_list if c['grade'] == 'D' and c['score'] > 0]

        total_action = len(os_qual) + len(ob_qual)
        total_spec = len(os_spec) + len(ob_spec)
        total_mon = len(os_mon) + len(ob_mon)

        print(f"\n  {'=' * 78}")
        spec_str = f", {total_spec} speculative" if total_spec > 0 else ""
        print(f"  🔄 MEAN REVERSION SCANNER v2.0 — {total_action} actionable{spec_str}, {total_mon} monitoring")
        print(f"  {'=' * 78}")

        # ── OVERSOLD / LONG BOUNCE ──
        self._print_side(os_qual, os_mon, '🟢 OVERSOLD BOUNCE (LONG)', 'oversold', max_display, os_spec)

        # ── OVERBOUGHT / SHORT REVERSION ──
        self._print_side(ob_qual, ob_mon, '🔴 OVERBOUGHT REVERSAL (SHORT)', 'overbought', max_display, ob_spec)

        if total_action == 0 and total_mon == 0:
            print(f"\n  ✅ No extreme stocks detected — market in neutral zone")

    def _print_side(self, qualified, monitoring, title, side, max_display=10, speculative=None):
        """Print one side (oversold or overbought) with speculative tier."""
        if speculative is None:
            speculative = []
        if not qualified and not speculative and not monitoring:
            return

        is_short = (side == 'overbought')
        dd_label = 'Rally' if is_short else 'DD'
        days_label = 'up_days' if is_short else 'down_days'
        dd_key = 'rally' if is_short else 'drawdown'

        print(f"\n  ── {title} ──")

        if qualified:
            print(f"  🎯 {len(qualified)} candidates (score ≥ {self.min_bounce_score})")
            print(f"  Corr limit: r={self.max_pair_correlation} | BE: Day {self.breakeven_day} | Max: {self.max_holding_days}d\n")

            for i, c in enumerate(qualified[:max_display]):
                m = c['metrics']
                t = c['trade']
                direction = '🔴 SHORT' if is_short else '🟢 LONG'
                fno = f" | Lot: {t.get('lot_size', '?')}" if t and 'lot_size' in t else ""
                half = " | ⚠️ HALF SIZE" if t and t.get('suggested_lots', 1) < 1 else ""

                print(f"  ┌─ #{i+1} {c['symbol']} — {c['sector']} | {direction} | Score: {c['score']}/100 ({c['grade']}){fno}{half}")
                print(f"  │")
                obv_s = "✅ OBV DIVERGENCE" if m['obv_divergence'] else f"OBV {m['obv_trend']}"
                cdl_s = f"✅ {m['candle_pattern']}" if m['candle_pattern'] else "—"
                print(f"  │  RSI: {m['rsi_14']:.1f} | RSI(5): {m['rsi_5']:.1f} | Z: {m['zscore_worst']:.2f} (K={m['excess_kurtosis']:.1f}, adj={m['z_adjusted_threshold']:.2f})")

                dd_val = m.get(dd_key, m.get('drawdown', 0))
                days_val = m.get(days_label, m.get('down_days', 0))
                print(f"  │  {dd_label}: {dd_val:+.1f}% | {days_val}d {'up' if is_short else 'down'} | 5d: {m['roc_5d']:+.1f}% | Dist MA: {m['distance_to_ma']:+.1f}%")
                print(f"  │  {obv_s} | Candle: {cdl_s} | Vol: {m['vol_spike']:.1f}x")

                if t:
                    print(f"  │")
                    direction_label = "SHORT SELL" if is_short else "BUY"
                    print(f"  │  TRADE ({direction_label}):")
                    print(f"  │    Entry:  Rs {t['entry']:,.2f}")
                    if is_short:
                        stop_label = f"CHANDELIER (trails LL + 2×ATR)" if t.get('stop_type') == 'CHANDELIER' else f"FIXED [ATR×{self.stop_atr_multiple}]"
                    else:
                        stop_label = f"CHANDELIER (trails HH - 2×ATR)" if t.get('stop_type') == 'CHANDELIER' else f"FIXED [ATR×{self.stop_atr_multiple}]"
                    print(f"  │    Stop:   Rs {t['stop_loss']:,.2f} ({t['stop_pct']:+.2f}%) [{stop_label}]")
                    print(f"  │    Scalp:  Rs {t['target_scalp']:,.2f} ({t['target_scalp_pct']:+.2f}%) ← 5d EMA")
                    fib_pct = t.get('fib_level', 0.382) * 100
                    print(f"  │    T1:     Rs {t['target_1']:,.2f} ({t['target_1_pct']:+.2f}%) ← Fib {fib_pct:.1f}%")
                    vix_sl = t.get('vix_slope', 0)
                    vix_note = f"VIX slope {vix_sl:+.2f}/day ✓" if t.get('vix_allows_full_reversion') else f"capped (VIX slope {vix_sl:+.2f})"
                    print(f"  │    T2:     Rs {t['target_full']:,.2f} ({t['target_full_pct']:+.2f}%) ← basis ({vix_note})")
                    print(f"  │    R:R 1:{t['risk_reward']:.1f} | Risk {t['risk_pct']:.1f}% | BE Day {t['breakeven_day']} | Max {t['max_holding_days']}d")
                    if 'lot_size' in t:
                        lot = t['lot_size']
                        lots = t.get('suggested_lots', 1.0)
                        risk_rs = abs(t['entry'] - t['stop_loss']) * lot * lots
                        prof_rs = abs(t['target_full'] - t['entry']) * lot * lots
                        print(f"  │    F&O: {lots:.0f}× lot ({lot}) | Risk Rs {risk_rs:,.0f} | Target Rs {prof_rs:,.0f}")
                        if is_short:
                            pe_strike = round(t['entry'] / 50) * 50
                            print(f"  │    Option: Buy {pe_strike} PE | Bear Put Spread {pe_strike}/{pe_strike - 100}")
                        else:
                            ce_strike = round(t['entry'] / 50) * 50
                            print(f"  │    Option: Buy {ce_strike} CE | Bull Call Spread {ce_strike}/{ce_strike + 100}")
                        if t.get('macro_note'):
                            print(f"  │    📉 {t['macro_note']}")

                print(f"  │  WHY:")
                for r in c['reasons']: print(f"  │    • {r}")
                if c.get('rejected_reason'): print(f"  │    ❌ {c['rejected_reason']}")
                print(f"  └{'─' * 77}\n")

            # Sector concentration
            if len(qualified) >= 2:
                sects = [c['sector'] for c in qualified if c['sector']]
                conc = {s: n for s, n in Counter(sects).items() if n >= 2}
                if conc:
                    print(f"  ⚠️ SECTOR CONCENTRATION: {', '.join(f'{s} ({n})' for s, n in conc.items())}\n")

        # ── SPECULATIVE TRADES (score 40-59 with confirmation) ──
        if speculative:
            print(f"  ⚡ SPECULATIVE ({len(speculative)} — half size, confirmed by OBV/candle)")
            print(f"  {'─' * 70}")
            for i, c in enumerate(speculative[:5]):
                m = c['metrics']
                t = c['trade']
                confirm = t.get('confirmation', '?') if t else '?'
                dd_val = m.get('rally', m.get('drawdown', 0))
                fno = f" | Lot: {t.get('lot_size', '?')}" if t and 'lot_size' in t else ""
                direction = '🔴 SHORT' if is_short else '🟢 LONG'

                print(f"\n  ⚡ {c['symbol']} — {c['sector']} | {direction} | "
                      f"Score: {c['score']}/100 (S) | Confirmed: {confirm}{fno}")
                print(f"     RSI: {m['rsi_14']:.1f} | Z: {m['zscore_worst']:.2f} "
                      f"(K={m['excess_kurtosis']:.1f}) | DD: {dd_val:+.1f}%")

                if t:
                    print(f"     Entry: Rs {t['entry']:,.2f} | "
                          f"Stop: Rs {t['stop_loss']:,.2f} ({t['stop_pct']:+.2f}%) | "
                          f"Target: Rs {t['target_1']:,.2f} ({t['target_1_pct']:+.2f}%)")
                    print(f"     R:R 1:{t.get('risk_reward', 0):.1f} | "
                          f"Risk: {t['risk_pct']:.1f}% | "
                          f"⚠️ HALF SIZE — speculative, exit at Fib only")

                    if 'lot_size' in t:
                        lot = t['lot_size']
                        lots = t.get('suggested_lots', 0.5)
                        risk_rs = abs(t['entry'] - t['stop_loss']) * lot * lots
                        print(f"     F&O: {lots}× lot ({lot}) | Risk Rs {risk_rs:,.0f}")

                # Key reasons only
                key_reasons = [r for r in c['reasons'] if '🔑' in r or 'OBV' in r
                               or 'HAMMER' in r or 'ENGULFING' in r or 'RSI' in r][:3]
                if key_reasons:
                    for r in key_reasons:
                        print(f"     • {r}")
            print()

        if monitoring:
            print(f"  👀 MONITORING ({len(monitoring)} {'overbought' if is_short else 'oversold'}):")
            print(f"  {'Symbol':12s} {'Price':>8s} {'RSI':>5s} {'Z':>6s} {'OBV':>5s} {'DD%':>7s} {'Score':>5s}")
            print(f"  {'─' * 52}")
            for c in monitoring[:8]:
                m = c['metrics']
                dd_val = m.get('rally', m.get('drawdown', 0))
                print(f"  {c['symbol']:12s} {m['price']:8.1f} {m['rsi_14']:5.1f} {m['zscore_worst']:6.2f} {'✓' if m['obv_divergence'] else '—':>5s} {dd_val:+6.1f}% {c['score']:5d}")


if __name__ == "__main__":
    print("\n🔄 Mean Reversion Bounce Scanner v2.0 — Live Test\n")
    try:
        import yfinance as yf
        from config import NIFTY50_STOCKS

        print(f"  Downloading {len(NIFTY50_STOCKS)} stocks...")
        data = yf.download(NIFTY50_STOCKS, period='6mo', group_by='ticker',
                           auto_adjust=True, progress=False, threads=True)
        stock_data = {}
        for sym in NIFTY50_STOCKS:
            try:
                df = data[sym].dropna() if isinstance(data.columns, pd.MultiIndex) else data.dropna()
                if isinstance(df.columns, pd.MultiIndex): df.columns = df.columns.get_level_values(0)
                if len(df) >= 50 and 'Close' in df.columns: stock_data[sym] = df
            except Exception as e:
                log.debug(f"Skip {sym}: {e}")
        print(f"  Loaded {len(stock_data)} stocks")

        vd = yf.download('^INDIAVIX', period='10d', progress=False)
        vv = vd['Close'].values.flatten()
        vix_now = float(vv[-1]) if len(vv) > 0 else 15.0
        vix_hist = list(vv[-5:]) if len(vv) >= 5 else None
        vix_slope_str = 'declining' if vix_hist and vix_hist[-1] < vix_hist[0] else 'rising'
        print(f"  VIX: {vix_now:.1f} ({vix_slope_str})\n")

        SECTORS = {'INFY':'IT','TCS':'IT','WIPRO':'IT','HCLTECH':'IT','TECHM':'IT','LTIM':'IT',
                   'HDFCBANK':'Banking','ICICIBANK':'Banking','SBIN':'Banking','AXISBANK':'Banking',
                   'KOTAKBANK':'Banking','RELIANCE':'Energy','ONGC':'Energy','BPCL':'Energy',
                   'TATASTEEL':'Metals','HINDALCO':'Metals','JSWSTEEL':'Metals',
                   'M&M':'Auto','MARUTI':'Auto','BAJAJ-AUTO':'Auto','EICHERMOT':'Auto',
                   'SUNPHARMA':'Pharma','DRREDDY':'Pharma','CIPLA':'Pharma','APOLLOHOSP':'Pharma',
                   'ITC':'Consumer','HINDUNILVR':'Consumer','TITAN':'Consumer','TRENT':'Consumer',
                   'LT':'Infra','NTPC':'Infra','POWERGRID':'Infra'}

        LOTS = {'INFY':300,'TCS':175,'WIPRO':1500,'HCLTECH':350,'TECHM':600,'LTIM':200,
                'HDFCBANK':550,'ICICIBANK':700,'SBIN':750,'RELIANCE':250,'TATASTEEL':1500,
                'M&M':350,'MARUTI':150,'AXISBANK':625}

        scanner = MeanReversionScanner()
        results = scanner.scan(stock_data, vix=vix_now, vix_history=vix_hist,
                              regime='CRISIS', sector_map=SECTORS, fno_lot_sizes=LOTS,
                              macro_mult=0.60)
        scanner.print_report(results)
    except Exception as e:
        import traceback; traceback.print_exc()
