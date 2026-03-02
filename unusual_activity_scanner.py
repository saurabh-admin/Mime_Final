#!/usr/bin/env python3
"""
unusual_activity_scanner.py — MIME V8: Institutional Footprint Detector

Reads the fingerprints that smart money leaves behind:
  1. VOLUME ANOMALY:   Unusual volume spikes vs 20-day average
  2. DELIVERY SURGE:   High delivery % = real buying, not day-trading noise
  3. ACCUMULATION:     Price flat + volume exploding = stealth accumulation
  4. OPTIONS ACTIVITY: Unusual OI buildup, PCR shifts, strike clustering
  5. BULK/BLOCK DEALS: Large institutional transactions on NSE
  6. FII/DII FLOWS:    Net institutional positioning direction
  7. INSIDER TRADES:   Promoter/director buying from SADA filings
  8. DARK POOL SIGNAL: Price-volume divergence (price dropping but delivery rising)

Outputs per-stock "Institutional Score" (0-100) and alert flags.

Usage:
    # Standalone
    python unusual_activity_scanner.py

    # Integration
    from unusual_activity_scanner import UnusualActivityScanner
    scanner = UnusualActivityScanner()
    report = scanner.scan_all(symbols=['RELIANCE.NS', 'TCS.NS', ...])
    score = report['RELIANCE.NS']['institutional_score']  # 0-100
"""

import os
import json
import time
import hashlib
import warnings
import traceback
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import yfinance as yf
    HAS_YF = True
except ImportError:
    HAS_YF = False

try:
    import xml.etree.ElementTree as ET
    HAS_XML = True
except ImportError:
    HAS_XML = False

warnings.filterwarnings('ignore')


# ============================================================
# CONFIGURATION
# ============================================================

CACHE_DIR = 'data_cache/unusual_activity'
CACHE_TTL = 1800  # 30 min cache for live data

# Volume thresholds — calibrated for NSE (Indian large-caps)
VOLUME_SPIKE_THRESHOLD = 1.5    # 1.5x 20-day avg = notable
VOLUME_EXTREME_THRESHOLD = 3.0  # 3x = extreme (likely institutional)
DELIVERY_HIGH_THRESHOLD = 55.0  # >55% delivery = above NSE average
DELIVERY_EXTREME_THRESHOLD = 70.0  # >70% = very strong hands

# OI thresholds
OI_SPIKE_THRESHOLD = 1.3        # 1.3x normal OI = notable
OI_EXTREME_THRESHOLD = 2.0      # 2x = unusual

# --- LIQUIDITY FILTERS (critical for Next50/Midcap illiquid chains) ---
MIN_TOTAL_OI = 1000             # Skip options analysis entirely if total OI < this
MIN_STRIKE_OI = 50              # Don't flag a strike as "unusual" if absolute OI < this
MIN_OI_FOR_PCR = 500            # PCR unreliable below this total OI per side
MIN_OI_FOR_BUILDUP = 200        # Volume/OI buildup meaningless below this

# Scoring weights (total = 100)
WEIGHTS = {
    'volume_anomaly': 20,
    'delivery_signal': 15,
    'accumulation': 15,
    'options_activity': 20,
    'bulk_block_deals': 10,
    'fii_dii_flow': 10,
    'insider_trades': 10,
}

# NSE session-based access (V2 approach — handles WAF/cookies properly)


# ============================================================
# SECTOR MAPPING (matches daily_signals_v2.py)
# ============================================================

STOCK_SECTOR = {
    'HDFCBANK': 'Banking', 'ICICIBANK': 'Banking', 'SBIN': 'Banking',
    'KOTAKBANK': 'Banking', 'AXISBANK': 'Banking', 'BANKBARODA': 'Banking',
    'PNB': 'Banking', 'INDUSINDBK': 'Banking', 'FEDERALBNK': 'Banking',
    'IDFCFIRSTB': 'Banking', 'CANBK': 'Banking',
    'BAJFINANCE': 'FinServ', 'BAJAJFINSV': 'FinServ', 'CHOLAFIN': 'FinServ',
    'SBILIFE': 'FinServ', 'HDFCLIFE': 'FinServ', 'ICICIPRULI': 'FinServ',
    'SBICARD': 'FinServ', 'HDFCAMC': 'FinServ', 'ICICIGI': 'FinServ',
    'MUTHOOTFIN': 'FinServ', 'MANAPPURAM': 'FinServ', 'LICHSGFIN': 'FinServ',
    'RECLTD': 'FinServ', 'PFC': 'FinServ',
    'INFY': 'IT', 'TCS': 'IT', 'HCLTECH': 'IT', 'WIPRO': 'IT', 'TECHM': 'IT',
    'LTIM': 'IT', 'PERSISTENT': 'IT', 'COFORGE': 'IT', 'MPHASIS': 'IT',
    'LTTS': 'IT', 'TATAELXSI': 'IT',
    'RELIANCE': 'Energy', 'ONGC': 'Energy', 'NTPC': 'Energy',
    'POWERGRID': 'Energy', 'COALINDIA': 'Energy', 'IOC': 'Energy',
    'HINDPETRO': 'Energy', 'GAIL': 'Energy', 'TATAPOWER': 'Energy',
    'NHPC': 'Energy', 'JSWENERGY': 'Energy',
    'TATASTEEL': 'Metals', 'JSWSTEEL': 'Metals', 'HINDALCO': 'Metals',
    'VEDL': 'Metals', 'JINDALSTEL': 'Metals', 'NMDC': 'Metals', 'SAIL': 'Metals',
    'MARUTI': 'Auto', 'M&M': 'Auto', 'TATAMOTORS': 'Auto',
    'BAJAJ-AUTO': 'Auto', 'HEROMOTOCO': 'Auto', 'EICHERMOT': 'Auto',
    'TVSMOTOR': 'Auto', 'MOTHERSON': 'Auto',
    'SUNPHARMA': 'Pharma', 'DRREDDY': 'Pharma', 'CIPLA': 'Pharma',
    'APOLLOHOSP': 'Pharma', 'DIVISLAB': 'Pharma', 'LUPIN': 'Pharma',
    'TORNTPHARM': 'Pharma', 'AUROPHARMA': 'Pharma', 'BIOCON': 'Pharma',
    'MAXHEALTH': 'Pharma', 'FORTIS': 'Pharma', 'ZYDUSLIFE': 'Pharma',
    'HINDUNILVR': 'FMCG', 'ITC': 'FMCG', 'NESTLEIND': 'FMCG',
    'BRITANNIA': 'FMCG', 'DABUR': 'FMCG', 'MARICO': 'FMCG',
    'GODREJCP': 'FMCG', 'COLPAL': 'FMCG', 'TATACONSUM': 'FMCG',
    'ASIANPAINT': 'Consumer', 'TITAN': 'Consumer', 'PIDILITIND': 'Consumer',
    'BERGEPAINT': 'Consumer', 'PAGEIND': 'Consumer', 'TRENT': 'Consumer',
    'BHARTIARTL': 'Telecom', 'INDHOTEL': 'Travel', 'IRCTC': 'Travel',
    'LT': 'Infra', 'ULTRACEMCO': 'Infra', 'ADANIENT': 'Infra',
    'ADANIPORTS': 'Infra', 'DLF': 'Infra', 'GRASIM': 'Infra',
    'SHREECEM': 'Infra', 'AMBUJACEM': 'Infra', 'OBEROIRLTY': 'Infra',
    'SIEMENS': 'Infra', 'ABB': 'Infra', 'HAL': 'Defence', 'BEL': 'Defence',
    'SRF': 'Chemicals', 'PIIND': 'Chemicals', 'DEEPAKNTR': 'Chemicals',
    'NAVINFLUOR': 'Chemicals',
}


# ============================================================
# MODULE 1: VOLUME & DELIVERY ANALYZER
# ============================================================

class VolumeAnalyzer:
    """Detects unusual volume and delivery patterns from yfinance data."""

    def __init__(self, lookback=60, avg_window=20):
        self.lookback = lookback
        self.avg_window = avg_window

    def analyze(self, df: pd.DataFrame, symbol: str = '', actual_delivery_pct: float = 0.0) -> Dict:
        """
        Analyze volume patterns for institutional footprints.

        Returns:
            {
                'volume_ratio': float,        # today vs 20d avg
                'volume_trend_5d': float,      # 5-day volume trend slope
                'delivery_pct': float,         # estimated delivery %
                'accumulation_signal': bool,   # price flat + volume spike
                'distribution_signal': bool,   # price dropping + volume spike
                'stealth_mode': bool,          # gradual volume increase over 5d
                'volume_score': float,         # 0-1 normalized
                'delivery_score': float,       # 0-1 normalized
                'accumulation_score': float,   # 0-1 normalized
            }
        """
        result = {
            'volume_ratio': 1.0, 'volume_trend_5d': 0.0,
            'delivery_pct': 0.0, 'accumulation_signal': False,
            'distribution_signal': False, 'stealth_mode': False,
            'volume_score': 0.0, 'delivery_score': 0.0,
            'accumulation_score': 0.0, 'alert': '',
        }

        if df is None or len(df) < self.avg_window + 5:
            return result

        try:
            vol = df['Volume'].values.astype(float)
            close = df['Close'].values.astype(float)
            high = df['High'].values.astype(float)
            low = df['Low'].values.astype(float)

            # --- Volume Ratio ---
            avg_vol = np.mean(vol[-self.avg_window-1:-1])  # exclude today
            if avg_vol <= 0:
                return result
            today_vol = vol[-1]
            vol_ratio = today_vol / avg_vol

            # --- 5-Day Volume Trend ---
            vol_5d = vol[-5:]
            if len(vol_5d) == 5 and vol_5d[0] > 0:
                vol_trend = (vol_5d[-1] / vol_5d[0]) - 1.0  # % change over 5 days
            else:
                vol_trend = 0.0

            # Stealth mode: each of last 5 days higher than previous
            stealth = all(vol[-i] > vol[-i-1] * 1.1 for i in range(1, min(5, len(vol))))

            # --- Delivery Data ---
            # Use ACTUAL delivery % from NSE Quote API when available
            # Falls back to price-action proxy if NSE data not fetched
            if actual_delivery_pct > 0:
                today_delivery = actual_delivery_pct
            else:
                # Proxy: (Close - Low) / (High - Low) as buying pressure estimate
                ranges = high[-self.avg_window:] - low[-self.avg_window:]
                closes_rel = close[-self.avg_window:] - low[-self.avg_window:]
                if len(ranges) > 0 and ranges[-1] > 0:
                    today_delivery = float((closes_rel[-1] / ranges[-1]) * 100)
                else:
                    today_delivery = 50.0

            # --- Accumulation Detection ---
            # Price change < 2% but volume > 1.5x = stealth accumulation
            price_chg_5d = abs((close[-1] / close[-5]) - 1.0) * 100
            accumulation = (price_chg_5d < 2.5) and (vol_ratio > VOLUME_SPIKE_THRESHOLD)

            # Distribution: price dropping > 1.5% + elevated volume
            price_drop = ((close[-1] / close[-5]) - 1.0) * 100
            distribution = (price_drop < -1.5) and (vol_ratio > VOLUME_SPIKE_THRESHOLD)

            # --- Scoring (calibrated for NSE daily reality) ---

            # Volume score: starts at 1.0x, full at 3x
            # At 1.2x → 0.10, 1.5x → 0.25, 2.0x → 0.50, 3.0x → 1.0
            vol_score = np.clip((vol_ratio - 1.0) / 2.0, 0, 1.0)

            # Volume rank: where does today sit vs last 20 days?
            # This catches stocks at upper end even without huge spikes
            vol_window = vol[-21:-1]
            if len(vol_window) >= 10:
                vol_rank = np.sum(vol[-1] > vol_window) / len(vol_window)
                vol_score = max(vol_score, vol_rank * 0.6)  # rank in top 10% → 0.54

            # Delivery score: NSE large-cap average delivery is 35-50%
            # Score starts at 35%, hits 1.0 at 70%+
            del_score = np.clip((today_delivery - 35.0) / 35.0, 0, 1.0)

            # Accumulation score: combines price flatness with volume spike
            acc_score = 0.0
            if accumulation:
                acc_score = min(1.0, vol_ratio / VOLUME_EXTREME_THRESHOLD) * 0.7
                acc_score += (1.0 - price_chg_5d / 5.0) * 0.3
            elif distribution:
                acc_score = -min(1.0, vol_ratio / VOLUME_EXTREME_THRESHOLD) * 0.5
            elif vol_ratio > 1.2 and price_chg_5d < 1.0:
                # Mild accumulation — volume slightly elevated, price very flat
                acc_score = 0.2 * (vol_ratio - 1.0)

            # Alert generation
            alert = ''
            if vol_ratio >= VOLUME_EXTREME_THRESHOLD:
                alert = f'🔴 EXTREME vol {vol_ratio:.1f}x'
            elif vol_ratio >= VOLUME_SPIKE_THRESHOLD:
                alert = f'🟠 HIGH vol {vol_ratio:.1f}x'
            elif vol_ratio >= 1.3:
                alert = f'🟡 Elevated vol {vol_ratio:.1f}x'
            if today_delivery > DELIVERY_HIGH_THRESHOLD:
                alert += f' | {today_delivery:.1f}% Delivery'
            if accumulation:
                alert += ' | ACCUMULATION'
            if stealth:
                alert += ' | STEALTH_BUILDUP'

            result.update({
                'volume_ratio': round(vol_ratio, 2),
                'volume_trend_5d': round(vol_trend, 3),
                'delivery_pct': round(today_delivery, 1),
                'accumulation_signal': accumulation,
                'distribution_signal': distribution,
                'stealth_mode': stealth,
                'volume_score': round(vol_score, 3),
                'delivery_score': round(del_score, 3),
                'accumulation_score': round(acc_score, 3),
                'alert': alert,
            })
        except Exception as e:
            result['alert'] = f'Volume analysis error: {e}'

        return result


# ============================================================
# MODULE 2: OPTIONS ACTIVITY DETECTOR
# ============================================================

class OptionsActivityDetector:
    """
    Detects unusual options activity — the clearest institutional footprint.

    Smart money buys options 2-5 days before major moves because:
    - Leverage (control 1 lot for fraction of stock cost)
    - Limited risk (max loss = premium paid)
    - Information edge gets amplified by options leverage
    """

    def __init__(self):
        self.cache = {}

    def analyze(self, symbol: str, spot_price: float = 0) -> Dict:
        """
        Fetch and analyze options chain for unusual activity.

        Uses yfinance options data when available.
        """
        result = {
            'pcr': 0.0,               # Put/Call ratio
            'pcr_change': 0.0,        # PCR change vs yesterday
            'max_pain': 0.0,          # Max pain strike
            'unusual_calls': [],       # Strikes with unusual call OI
            'unusual_puts': [],        # Strikes with unusual put OI
            'oi_concentration': '',    # Where OI is clustered
            'call_buildup': False,     # Significant call OI addition
            'put_buildup': False,      # Significant put OI addition
            'options_score': 0.0,      # 0-1 normalized
            'alert': '',
            'available': False,
        }

        if not HAS_YF:
            return result

        try:
            ticker = yf.Ticker(symbol)
            if not hasattr(ticker, 'options') or not ticker.options:
                return result

            # Get nearest expiry
            expiry = ticker.options[0]
            chain = ticker.option_chain(expiry)
            calls = chain.calls
            puts = chain.puts

            if calls.empty or puts.empty:
                return result

            result['available'] = True

            # --- PCR (Put/Call Ratio) ---
            total_call_oi = calls['openInterest'].sum()
            total_put_oi = puts['openInterest'].sum()
            total_oi = total_call_oi + total_put_oi

            # --- LIQUIDITY GATE ---
            # Illiquid chains produce garbage signals. Skip entirely.
            if total_oi < MIN_TOTAL_OI:
                result['alert'] = (f'⚠️ ILLIQUID chain (total OI={total_oi:,.0f} < '
                                   f'{MIN_TOTAL_OI:,}) — options data unreliable, skipped')
                result['options_score'] = 0.0
                result['available'] = False  # Mark as not usable
                return result

            if total_call_oi > MIN_OI_FOR_PCR:
                pcr = total_put_oi / total_call_oi
            else:
                pcr = 1.0  # Default neutral — too few calls to compute reliable PCR

            # PCR interpretation:
            # > 1.5 = extreme fear (contrarian bullish)
            # < 0.5 = extreme greed (contrarian bearish)
            # 0.8-1.2 = balanced

            # --- Max Pain ---
            if spot_price > 0:
                max_pain = self._compute_max_pain(calls, puts, spot_price)
            else:
                max_pain = 0.0

            # --- Unusual OI Detection ---
            # Find strikes where OI is significantly above average
            call_oi = calls[['strike', 'openInterest', 'volume', 'impliedVolatility']].copy()
            put_oi = puts[['strike', 'openInterest', 'volume', 'impliedVolatility']].copy()

            avg_call_oi = call_oi['openInterest'].mean()
            avg_put_oi = put_oi['openInterest'].mean()

            unusual_calls = []
            unusual_puts = []

            if avg_call_oi > 0:
                hot_calls = call_oi[
                    (call_oi['openInterest'] > avg_call_oi * OI_EXTREME_THRESHOLD) &
                    (call_oi['openInterest'] >= MIN_STRIKE_OI)  # Absolute floor
                ]
                for _, row in hot_calls.iterrows():
                    unusual_calls.append({
                        'strike': float(row['strike']),
                        'oi': int(row['openInterest']),
                        'volume': int(row['volume']) if pd.notna(row['volume']) else 0,
                        'iv': round(float(row['impliedVolatility']), 3) if pd.notna(row['impliedVolatility']) else 0,
                        'oi_ratio': round(row['openInterest'] / avg_call_oi, 1),
                    })

            if avg_put_oi > 0:
                hot_puts = put_oi[
                    (put_oi['openInterest'] > avg_put_oi * OI_EXTREME_THRESHOLD) &
                    (put_oi['openInterest'] >= MIN_STRIKE_OI)  # Absolute floor
                ]
                for _, row in hot_puts.iterrows():
                    unusual_puts.append({
                        'strike': float(row['strike']),
                        'oi': int(row['openInterest']),
                        'volume': int(row['volume']) if pd.notna(row['volume']) else 0,
                        'iv': round(float(row['impliedVolatility']), 3) if pd.notna(row['impliedVolatility']) else 0,
                        'oi_ratio': round(row['openInterest'] / avg_put_oi, 1),
                    })

            # --- Volume vs OI (Buildup Detection) ---
            call_vol_total = calls['volume'].sum() if 'volume' in calls.columns else 0
            put_vol_total = puts['volume'].sum() if 'volume' in puts.columns else 0
            call_buildup = (call_vol_total > total_call_oi * 0.15 and
                            total_call_oi >= MIN_OI_FOR_BUILDUP)
            put_buildup = (put_vol_total > total_put_oi * 0.15 and
                           total_put_oi >= MIN_OI_FOR_BUILDUP)

            # --- OI Concentration ---
            # Where is the wall? Highest call OI = resistance, highest put OI = support
            if not calls.empty:
                max_call_strike = calls.loc[calls['openInterest'].idxmax(), 'strike']
            else:
                max_call_strike = 0
            if not puts.empty:
                max_put_strike = puts.loc[puts['openInterest'].idxmax(), 'strike']
            else:
                max_put_strike = 0

            oi_conc = f"Support@{max_put_strike:.0f} | Resistance@{max_call_strike:.0f}"

            # --- Scoring ---
            options_score = 0.0

            # PCR extreme = interesting
            if pcr > 1.5 or pcr < 0.5:
                options_score += 0.3
            elif pcr > 1.2 or pcr < 0.7:
                options_score += 0.15

            # Unusual OI = institutional
            if unusual_calls:
                options_score += min(0.3, len(unusual_calls) * 0.1)
            if unusual_puts:
                options_score += min(0.2, len(unusual_puts) * 0.1)

            # Buildup = conviction
            if call_buildup:
                options_score += 0.1
            if put_buildup:
                options_score += 0.1

            options_score = min(1.0, options_score)

            # Alert
            alert = ''
            if pcr > 1.5:
                alert = f'🔴 EXTREME PUT loading (PCR={pcr:.2f}) — contrarian BULLISH'
            elif pcr < 0.5:
                alert = f'🟢 EXTREME CALL loading (PCR={pcr:.2f}) — contrarian BEARISH'
            if unusual_calls:
                alert += f' | {len(unusual_calls)} unusual call strikes'
            if unusual_puts:
                alert += f' | {len(unusual_puts)} unusual put strikes'

            result.update({
                'pcr': round(pcr, 3),
                'max_pain': max_pain,
                'unusual_calls': unusual_calls[:5],
                'unusual_puts': unusual_puts[:5],
                'oi_concentration': oi_conc,
                'call_buildup': call_buildup,
                'put_buildup': put_buildup,
                'options_score': round(options_score, 3),
                'alert': alert.strip(),
            })
        except Exception as e:
            result['alert'] = f'Options error: {e}'

        return result

    def analyze_nse_chain(self, nse_chain_data: list, spot_price: float = 0) -> Dict:
        """
        Analyze options chain from NSE JSON API (real-time, more accurate than yfinance).
        Falls back to yfinance-based analyze() if NSE data is empty.
        """
        result = {
            'pcr': 0.0, 'pcr_change': 0.0, 'max_pain': 0.0,
            'unusual_calls': [], 'unusual_puts': [],
            'oi_concentration': '', 'call_buildup': False, 'put_buildup': False,
            'options_score': 0.0, 'alert': '', 'available': False,
        }

        if not nse_chain_data:
            return result

        try:
            calls_data, puts_data = [], []
            for item in nse_chain_data:
                if 'CE' in item:
                    calls_data.append(item['CE'])
                if 'PE' in item:
                    puts_data.append(item['PE'])

            if not calls_data or not puts_data:
                return result

            result['available'] = True
            cdf = pd.DataFrame(calls_data)
            pdf = pd.DataFrame(puts_data)

            total_call_oi = cdf['openInterest'].sum()
            total_put_oi = pdf['openInterest'].sum()
            total_oi = total_call_oi + total_put_oi

            # --- LIQUIDITY GATE ---
            if total_oi < MIN_TOTAL_OI:
                result['alert'] = (f'⚠️ ILLIQUID chain (total OI={total_oi:,.0f} < '
                                   f'{MIN_TOTAL_OI:,}) — options data unreliable, skipped')
                result['options_score'] = 0.0
                result['available'] = False
                return result

            pcr = total_put_oi / total_call_oi if total_call_oi > MIN_OI_FOR_PCR else 1.0

            # Max pain from NSE data
            if spot_price > 0:
                max_pain = self._compute_max_pain(cdf, pdf, spot_price)
            else:
                max_pain = 0.0

            # Unusual OI detection
            avg_call_oi = cdf['openInterest'].mean()
            avg_put_oi = pdf['openInterest'].mean()
            unusual_calls, unusual_puts = [], []

            if avg_call_oi > 0:
                hot = cdf[
                    (cdf['openInterest'] > avg_call_oi * OI_EXTREME_THRESHOLD) &
                    (cdf['openInterest'] >= MIN_STRIKE_OI)
                ]
                for _, row in hot.iterrows():
                    unusual_calls.append({
                        'strike': float(row.get('strikePrice', 0)),
                        'oi': int(row['openInterest']),
                        'volume': int(row.get('totalTradedVolume', 0)),
                        'iv': round(float(row.get('impliedVolatility', 0)), 3),
                        'oi_ratio': round(row['openInterest'] / avg_call_oi, 1),
                    })

            if avg_put_oi > 0:
                hot = pdf[
                    (pdf['openInterest'] > avg_put_oi * OI_EXTREME_THRESHOLD) &
                    (pdf['openInterest'] >= MIN_STRIKE_OI)
                ]
                for _, row in hot.iterrows():
                    unusual_puts.append({
                        'strike': float(row.get('strikePrice', 0)),
                        'oi': int(row['openInterest']),
                        'volume': int(row.get('totalTradedVolume', 0)),
                        'iv': round(float(row.get('impliedVolatility', 0)), 3),
                        'oi_ratio': round(row['openInterest'] / avg_put_oi, 1),
                    })

            # OI concentration (support/resistance walls)
            max_call_strike = cdf.loc[cdf['openInterest'].idxmax(), 'strikePrice'] if not cdf.empty else 0
            max_put_strike = pdf.loc[pdf['openInterest'].idxmax(), 'strikePrice'] if not pdf.empty else 0
            oi_conc = f"Support@{max_put_strike:.0f} | Resistance@{max_call_strike:.0f}"

            # Volume vs OI buildup
            call_vol = cdf['totalTradedVolume'].sum() if 'totalTradedVolume' in cdf.columns else 0
            put_vol = pdf['totalTradedVolume'].sum() if 'totalTradedVolume' in pdf.columns else 0
            call_buildup = (call_vol > total_call_oi * 0.15 and
                            total_call_oi >= MIN_OI_FOR_BUILDUP)
            put_buildup = (put_vol > total_put_oi * 0.15 and
                           total_put_oi >= MIN_OI_FOR_BUILDUP)

            # Scoring
            options_score = 0.0
            if pcr > 1.5 or pcr < 0.5:
                options_score += 0.3
            elif pcr > 1.2 or pcr < 0.7:
                options_score += 0.15
            if unusual_calls:
                options_score += min(0.3, len(unusual_calls) * 0.1)
            if unusual_puts:
                options_score += min(0.2, len(unusual_puts) * 0.1)
            if call_buildup:
                options_score += 0.1
            if put_buildup:
                options_score += 0.1

            alert = ''
            if pcr > 1.5:
                alert = f'🔴 EXTREME PUT loading (PCR={pcr:.2f}) — contrarian BULLISH'
            elif pcr < 0.5:
                alert = f'🟢 EXTREME CALL loading (PCR={pcr:.2f}) — contrarian BEARISH'
            if unusual_calls:
                alert += f' | {len(unusual_calls)} unusual call strikes'
            if unusual_puts:
                alert += f' | {len(unusual_puts)} unusual put strikes'

            result.update({
                'pcr': round(pcr, 3), 'max_pain': max_pain,
                'unusual_calls': unusual_calls[:5], 'unusual_puts': unusual_puts[:5],
                'oi_concentration': oi_conc, 'call_buildup': call_buildup,
                'put_buildup': put_buildup,
                'options_score': round(min(1.0, options_score), 3),
                'alert': alert.strip(),
            })
        except Exception as e:
            result['alert'] = f'NSE options error: {e}'

        return result

    def _compute_max_pain(self, calls, puts, spot):
        """Max pain = strike where option writers lose minimum money."""
        try:
            # Handle both yfinance ('strike') and NSE ('strikePrice') column names
            strike_col = 'strikePrice' if 'strikePrice' in calls.columns else 'strike'
            strikes = sorted(set(calls[strike_col].tolist() + puts[strike_col].tolist()))
            if not strikes:
                return 0.0

            min_pain = float('inf')
            max_pain_strike = spot

            for strike in strikes:
                pain = 0.0
                for _, c in calls.iterrows():
                    if strike > c[strike_col]:
                        pain += (strike - c[strike_col]) * c['openInterest']
                for _, p in puts.iterrows():
                    if strike < p[strike_col]:
                        pain += (p[strike_col] - strike) * p['openInterest']
                if pain < min_pain:
                    min_pain = pain
                    max_pain_strike = strike

            return float(max_pain_strike)
        except:
            return 0.0


# ============================================================
# MODULE 3: NSE DATA SCRAPER (Bulk/Block Deals, FII/DII)
# ============================================================

class NSEDataScraper:
    """
    Scrapes NSE website using persistent session cookies.
    V2: Uses requests.Session() with retry adapter to bypass NSE WAF.
    Falls back gracefully if NSE blocks requests or requests lib missing.
    """

    def __init__(self):
        self.base_url = 'https://www.nseindia.com'
        self.session = None
        if HAS_REQUESTS:
            self.session = requests.Session()
            self.session.headers.update({
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                              '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': '*/*',
                'Accept-Language': 'en-US,en;q=0.9',
                'Accept-Encoding': 'gzip, deflate, br',
                'Referer': 'https://www.nseindia.com/',
            })
            retries = Retry(total=3, backoff_factor=1,
                            status_forcelist=[401, 403, 429, 500, 502, 503, 504])
            self.session.mount('https://', HTTPAdapter(max_retries=retries))
            self._initialize_session()

    def _initialize_session(self):
        """Hit NSE homepage first to get session cookies (required for API)."""
        if not self.session:
            return
        try:
            self.session.get(self.base_url, timeout=10)
        except Exception as e:
            print(f"  ⚠️ Could not initialize NSE session: {e}")

    def _fetch_api(self, endpoint: str) -> dict:
        """Fetch NSE API endpoint using session cookies."""
        if not self.session:
            return {}
        url = f"{self.base_url}{endpoint}"
        try:
            response = self.session.get(url, timeout=10)
            if response.status_code == 200:
                return response.json()
        except Exception:
            pass
        return {}

    # --- LIVE DATA (from V2) ---

    def fetch_live_delivery_data(self, symbol: str) -> float:
        """Fetch ACTUAL delivery % from NSE Quote API (not proxy)."""
        clean = symbol.replace('.NS', '').replace('&', '%26')
        data = self._fetch_api(f'/api/quote-equity?symbol={clean}')
        try:
            return float(data.get('securityWiseDP', {}).get('deliveryToTradedQuantity', 0.0))
        except (ValueError, TypeError):
            return 0.0

    def fetch_live_option_chain(self, symbol: str) -> list:
        """Fetch real-time option chain from NSE (not yfinance delayed data)."""
        clean = symbol.replace('.NS', '').replace('&', '%26')
        data = self._fetch_api(f'/api/option-chain-equities?symbol={clean}')
        return data.get('filtered', {}).get('data', [])

    # --- INSTITUTIONAL DATA ---

    def fetch_bulk_block_deals(self) -> List[Dict]:
        """
        Fetch today's bulk and block deals from NSE.
        Bulk deal = >0.5% of shares traded by single entity
        Block deal = 5L+ shares at negotiated price (institutions only)
        """
        deals = []
        for deal_type in ['bulk-deals', 'block-deals']:
            try:
                data = self._fetch_api(
                    f'/api/snapshot-capital-market-{deal_type}?index=equities')
                for item in data.get('data', []):
                    deals.append({
                        'type': 'BULK' if 'bulk' in deal_type else 'BLOCK',
                        'symbol': item.get('symbol', ''),
                        'client': item.get('clientName', ''),
                        'action': item.get('buySell', ''),
                        'quantity': item.get('quantity', 0),
                        'price': item.get('price', 0),
                        'date': item.get('date', ''),
                    })
            except Exception:
                pass
        return deals

    def fetch_fii_dii_data(self) -> Dict:
        """
        Fetch FII/DII daily activity — net buying/selling.
        This is the most important macro flow data.
        """
        result = {
            'fii_net': 0.0, 'dii_net': 0.0,
            'fii_buy': 0.0, 'fii_sell': 0.0,
            'dii_buy': 0.0, 'dii_sell': 0.0,
            'flow_signal': 'NEUTRAL', 'available': False,
        }

        try:
            data = self._fetch_api('/api/fiidiiTradeReact')
            if not data:
                return result
            for item in data:
                cat = item.get('category', '')
                if 'FII' in cat or 'FPI' in cat:
                    result['fii_buy'] = float(item.get('buyValue', 0))
                    result['fii_sell'] = float(item.get('sellValue', 0))
                    result['fii_net'] = result['fii_buy'] - result['fii_sell']
                elif 'DII' in cat:
                    result['dii_buy'] = float(item.get('buyValue', 0))
                    result['dii_sell'] = float(item.get('sellValue', 0))
                    result['dii_net'] = result['dii_buy'] - result['dii_sell']

            result['available'] = True

            # Signal interpretation
            if result['fii_net'] > 1000:
                result['flow_signal'] = 'STRONG_BULLISH' if result['dii_net'] > 0 else 'FII_BULLISH'
            elif result['fii_net'] < -1000:
                result['flow_signal'] = 'STRONG_BEARISH' if result['dii_net'] < 0 else 'FII_SELLING_DII_ABSORBING'
            elif result['dii_net'] > 1000:
                result['flow_signal'] = 'DII_SUPPORT'
            elif result['dii_net'] < -1000:
                result['flow_signal'] = 'DII_SELLING'
        except Exception:
            pass

        return result

    def fetch_insider_trades(self) -> List[Dict]:
        """
        Fetch recent insider/SADA trades.
        Promoter buying their own stock = strongest conviction signal.
        """
        trades = []
        try:
            d1 = (datetime.now() - timedelta(days=7)).strftime("%d-%m-%Y")
            d2 = datetime.now().strftime("%d-%m-%Y")
            data = self._fetch_api(
                f'/api/corporates-pit?index=equities&from_date={d1}&to_date={d2}')
            for item in data.get('data', []):
                trades.append({
                    'symbol': item.get('symbol', ''),
                    'person': item.get('acqName', ''),
                    'category': item.get('personCategory', ''),
                    'action': item.get('secAcq', ''),
                    'quantity': item.get('secVal', 0),
                    'date': item.get('date', ''),
                })
        except Exception:
            pass
        return trades


# ============================================================
# MODULE 4: PRICE-VOLUME DIVERGENCE DETECTOR
# ============================================================

class DivergenceDetector:
    """
    Detects price-volume divergences that signal institutional activity.

    Key patterns:
    - Price down + Volume up + Delivery high = Institutional ACCUMULATION
    - Price up + Volume down = Weak rally (distribution coming)
    - Price flat + Volume exploding = Pre-event positioning
    """

    def analyze(self, df: pd.DataFrame) -> Dict:
        result = {
            'divergence_type': 'NONE',
            'divergence_score': 0.0,
            'price_trend_5d': 0.0,
            'volume_trend_5d': 0.0,
            'pattern': '',
        }

        if df is None or len(df) < 25:
            return result

        try:
            close = df['Close'].values.astype(float)
            vol = df['Volume'].values.astype(float)
            high = df['High'].values.astype(float)
            low = df['Low'].values.astype(float)

            # 5-day trends
            price_5d = (close[-1] / close[-5] - 1) * 100
            vol_avg_prev = np.mean(vol[-10:-5])
            vol_avg_recent = np.mean(vol[-5:])
            vol_5d = (vol_avg_recent / vol_avg_prev - 1) * 100 if vol_avg_prev > 0 else 0

            # Buying pressure proxy (Williams %R concept)
            # Close near high = buying pressure, close near low = selling pressure
            ranges_5d = high[-5:] - low[-5:]
            buy_pressure_5d = np.mean(
                np.where(ranges_5d > 0, (close[-5:] - low[-5:]) / ranges_5d, 0.5)
            )

            # Divergence patterns — thresholds calibrated for NSE daily reality
            div_type = 'NONE'
            div_score = 0.0
            pattern = ''

            if price_5d < -0.5 and vol_5d > 15:
                # Price falling + Volume surging
                if buy_pressure_5d > 0.50:
                    div_type = 'STEALTH_ACCUMULATION'
                    div_score = min(1.0, (vol_5d / 60) * buy_pressure_5d)
                    pattern = 'Price declining but buying pressure high + volume surge = institutional accumulation'
                else:
                    div_type = 'PANIC_SELLING'
                    div_score = -min(1.0, vol_5d / 60)
                    pattern = 'Price + buying pressure both falling with volume = genuine selling'

            elif price_5d > 0.5 and vol_5d < -10:
                div_type = 'WEAK_RALLY'
                div_score = -0.3
                pattern = 'Price rising on declining volume = unsustainable rally'

            elif abs(price_5d) < 1.5 and vol_5d > 20:
                div_type = 'PRE_EVENT_POSITIONING'
                div_score = 0.6
                pattern = 'Price flat but volume rising = pre-event positioning'

            elif price_5d > 1.5 and vol_5d > 20:
                div_type = 'BREAKOUT_WITH_VOLUME'
                div_score = 0.7
                pattern = 'Strong price + volume = genuine institutional-backed move'

            elif price_5d < -1.5 and vol_5d < -10:
                div_type = 'EXHAUSTION_SELLING'
                div_score = 0.4
                pattern = 'Price dropping + volume drying = selling exhaustion'

            # Subtle divergence: mild signals still get some score
            elif buy_pressure_5d > 0.60 and vol_5d > 5:
                div_type = 'MILD_ACCUMULATION'
                div_score = 0.25
                pattern = f'Buying pressure elevated ({buy_pressure_5d:.0%}) with mild volume uptick'
            elif buy_pressure_5d < 0.35 and vol_5d > 5:
                div_type = 'MILD_DISTRIBUTION'
                div_score = -0.2
                pattern = f'Selling pressure ({buy_pressure_5d:.0%}) with mild volume uptick'

            result.update({
                'divergence_type': div_type,
                'divergence_score': round(div_score, 3),
                'price_trend_5d': round(price_5d, 2),
                'volume_trend_5d': round(vol_5d, 1),
                'buy_pressure': round(buy_pressure_5d, 3),
                'pattern': pattern,
            })

        except Exception as e:
            result['pattern'] = f'Divergence error: {e}'

        return result


# ============================================================
# MODULE 5: MULTI-DAY ACCUMULATION TRACKER
# ============================================================

class AccumulationTracker:
    """
    Tracks multi-day accumulation/distribution patterns.
    Institutions don't buy in one day — they spread over 3-10 days.
    """

    def analyze(self, df: pd.DataFrame, lookback: int = 10) -> Dict:
        result = {
            'accumulation_days': 0,
            'distribution_days': 0,
            'net_accumulation': 0,
            'ad_ratio': 0.0,
            'money_flow_index': 0.0,
            'chaikin_money_flow': 0.0,
            'score': 0.0,
        }

        if df is None or len(df) < lookback + 5:
            return result

        try:
            close = df['Close'].values.astype(float)
            high = df['High'].values.astype(float)
            low = df['Low'].values.astype(float)
            vol = df['Volume'].values.astype(float)

            # Accumulation/Distribution over lookback
            acc_days = 0
            dist_days = 0

            for i in range(-lookback, 0):
                rng = high[i] - low[i]
                if rng > 0:
                    clv = ((close[i] - low[i]) - (high[i] - close[i])) / rng
                else:
                    clv = 0.0

                if clv > 0.2:
                    acc_days += 1
                elif clv < -0.2:
                    dist_days += 1

            net = acc_days - dist_days
            ratio = acc_days / max(dist_days, 1)

            # --- Chaikin Money Flow (20-day) ---
            n = min(20, len(close) - 1)
            cmf_period = slice(-n, None)
            rng_arr = high[cmf_period] - low[cmf_period]
            with np.errstate(divide='ignore', invalid='ignore'):
                mf_mult = np.where(rng_arr > 0,
                                   ((close[cmf_period] - low[cmf_period]) -
                                    (high[cmf_period] - close[cmf_period])) / rng_arr,
                                   0.0)
            mf_vol = mf_mult * vol[cmf_period]
            total_vol = np.sum(vol[cmf_period])
            cmf = float(np.sum(mf_vol) / total_vol) if total_vol > 0 else 0.0

            # --- Money Flow Index (MFI) — volume-weighted RSI ---
            typical_price = (high + low + close) / 3.0
            raw_mf = typical_price * vol
            mfi_period = 14
            if len(close) > mfi_period + 2:
                pos_mf = 0.0
                neg_mf = 0.0
                for i in range(-mfi_period, 0):
                    if typical_price[i] > typical_price[i-1]:
                        pos_mf += raw_mf[i]
                    else:
                        neg_mf += raw_mf[i]
                mfi = 100.0 - (100.0 / (1.0 + pos_mf / max(neg_mf, 1)))
            else:
                mfi = 50.0

            # Scoring — calibrated for typical NSE CMF range (-0.10 to +0.10)
            score = 0.0

            # A/D days (out of 10)
            if net >= 4:
                score += 0.4
            elif net >= 2:
                score += 0.25
            elif net >= 1:
                score += 0.10
            elif net <= -4:
                score -= 0.35
            elif net <= -2:
                score -= 0.20

            # A/D ratio bonus
            if ratio >= 3.0:
                score += 0.15  # 3:1 accumulation vs distribution
            elif ratio >= 2.0:
                score += 0.08

            # CMF — most NSE stocks sit between -0.08 and +0.08
            if cmf > 0.10:
                score += 0.3
            elif cmf > 0.05:
                score += 0.20
            elif cmf > 0.02:
                score += 0.10
            elif cmf < -0.10:
                score -= 0.25
            elif cmf < -0.05:
                score -= 0.15

            # MFI — volume-weighted RSI (50 = neutral)
            if mfi > 65:
                score += 0.25  # Strong money inflow
            elif mfi > 55:
                score += 0.12  # Mild inflow
            elif mfi < 35:
                score -= 0.20  # Strong outflow
            elif mfi < 45:
                score -= 0.10  # Mild outflow

            score = np.clip(score, -1.0, 1.0)

            result.update({
                'accumulation_days': acc_days,
                'distribution_days': dist_days,
                'net_accumulation': net,
                'ad_ratio': round(ratio, 2),
                'money_flow_index': round(mfi, 1),
                'chaikin_money_flow': round(cmf, 4),
                'score': round(score, 3),
            })
        except Exception:
            pass

        return result


# ============================================================
# MAIN ENGINE
# ============================================================

class UnusualActivityScanner:
    """
    Master scanner — runs all detectors and produces a unified
    Institutional Score (0-100) per stock.
    """

    def __init__(self):
        self.volume_analyzer = VolumeAnalyzer()
        self.options_detector = OptionsActivityDetector()
        self.nse_scraper = NSEDataScraper()
        self.divergence_detector = DivergenceDetector()
        self.accumulation_tracker = AccumulationTracker()

    def scan_stock(self, symbol: str, df: pd.DataFrame = None) -> Dict:
        """
        Full scan of a single stock.

        Returns:
            {
                'symbol': str,
                'institutional_score': 0-100,
                'signal': 'ACCUMULATION' | 'DISTRIBUTION' | 'NEUTRAL' | 'ALERT',
                'volume': {...},
                'options': {...},
                'divergence': {...},
                'accumulation': {...},
                'alerts': [...],
                'risk_adjustment': float (0.5-1.2),
            }
        """
        clean = symbol.replace('.NS', '')

        # Fetch data if not provided
        if df is None and HAS_YF:
            try:
                ticker = yf.Ticker(symbol)
                df = ticker.history(period='3mo')
            except:
                df = None

        # Fetch LIVE NSE data (actual delivery %, real-time option chain)
        live_delivery_pct = self.nse_scraper.fetch_live_delivery_data(clean)
        live_option_chain = self.nse_scraper.fetch_live_option_chain(clean)

        # Run all detectors
        price = float(df['Close'].values[-1]) if df is not None and len(df) > 0 else 0
        vol_result = self.volume_analyzer.analyze(df, symbol, actual_delivery_pct=live_delivery_pct)

        # Options: prefer NSE live chain, fallback to yfinance
        if live_option_chain:
            opt_result = self.options_detector.analyze_nse_chain(live_option_chain, spot_price=price)
        else:
            opt_result = self.options_detector.analyze(symbol, spot_price=price)

        div_result = self.divergence_detector.analyze(df)
        acc_result = self.accumulation_tracker.analyze(df)

        # Collect alerts
        alerts = []
        if vol_result['alert']:
            alerts.append(vol_result['alert'])
        if opt_result['alert']:
            alerts.append(opt_result['alert'])
        if div_result['pattern'] and div_result['divergence_type'] != 'NONE':
            alerts.append(f"{div_result['divergence_type']}: {div_result['pattern']}")

        # --- Compute Institutional Score (0-100) ---
        raw_score = 0.0
        max_possible = 0.0  # Track what's actually measurable

        # Volume anomaly (max 20 pts) — always available from yfinance
        raw_score += vol_result['volume_score'] * WEIGHTS['volume_anomaly']
        max_possible += WEIGHTS['volume_anomaly']

        # Delivery signal (max 15 pts)
        if vol_result['delivery_pct'] > 0:
            raw_score += vol_result['delivery_score'] * WEIGHTS['delivery_signal']
            max_possible += WEIGHTS['delivery_signal']

        # Accumulation pattern (max 15 pts)
        acc_combined = max(0, vol_result.get('accumulation_score', 0)) * 0.3 + max(0, acc_result['score']) * 0.7
        raw_score += min(1.0, acc_combined) * WEIGHTS['accumulation']
        max_possible += WEIGHTS['accumulation']

        # Options activity (max 20 pts) — may be empty if NSE blocked
        if opt_result.get('available', False):
            raw_score += opt_result['options_score'] * WEIGHTS['options_activity']
            max_possible += WEIGHTS['options_activity']

        # Divergence (bonus up to 8 pts)
        if div_result['divergence_score'] > 0:
            raw_score += div_result['divergence_score'] * 8
        elif div_result['divergence_score'] < 0:
            raw_score += div_result['divergence_score'] * 4  # Mild penalty
        max_possible += 8

        # Normalize: scale to 0-100 based on what's actually measurable
        # This prevents dead modules from dragging scores to zero
        if max_possible > 0:
            institutional_score = min(100, max(0, (raw_score / max_possible) * 100))
        else:
            institutional_score = 0

        # --- Signal Classification (calibrated for real daily scores) ---
        signal = 'NEUTRAL'
        if institutional_score >= 50 and acc_result['score'] > 0.15:
            signal = 'STRONG_ACCUMULATION'
        elif institutional_score >= 35 and acc_result['score'] > 0:
            signal = 'ACCUMULATION'
        elif institutional_score >= 35 and acc_result['score'] < -0.15:
            signal = 'DISTRIBUTION'
        elif institutional_score >= 30 and acc_result['score'] > 0.05:
            signal = 'MILD_ACCUMULATION'
        elif vol_result['volume_ratio'] > VOLUME_EXTREME_THRESHOLD:
            signal = 'VOLUME_ALERT'
        elif div_result['divergence_type'] in ('STEALTH_ACCUMULATION', 'PRE_EVENT_POSITIONING', 'BREAKOUT_WITH_VOLUME'):
            signal = 'ALERT'
        elif div_result['divergence_type'] in ('PANIC_SELLING', 'MILD_DISTRIBUTION'):
            signal = 'DISTRIBUTION'

        # --- Risk Adjustment ---
        risk_adj = 1.0
        if signal == 'STRONG_ACCUMULATION':
            risk_adj = 1.10
        elif signal in ('ACCUMULATION', 'MILD_ACCUMULATION'):
            risk_adj = 1.05
        elif signal == 'DISTRIBUTION':
            risk_adj = 0.80
        elif div_result['divergence_type'] == 'WEAK_RALLY':
            risk_adj = 0.85
        elif div_result['divergence_type'] == 'PANIC_SELLING':
            risk_adj = 0.70

        return {
            'symbol': clean,
            'institutional_score': round(institutional_score, 1),
            'signal': signal,
            'risk_adjustment': round(risk_adj, 3),
            'volume': vol_result,
            'options': opt_result,
            'divergence': div_result,
            'accumulation': acc_result,
            'alerts': alerts,
            'sector': STOCK_SECTOR.get(clean, 'Other'),
        }

    def scan_all(self, symbols: List[str], stock_data: Dict = None,
                 verbose: bool = True) -> Dict:
        """
        Scan multiple stocks and produce a comprehensive report.

        Args:
            symbols: List of NSE symbols (e.g., ['RELIANCE.NS', 'TCS.NS'])
            stock_data: Optional dict of {symbol: DataFrame} (avoids re-fetching)
            verbose: Print report to console

        Returns:
            {
                'timestamp': ...,
                'fii_dii': {...},
                'bulk_deals': [...],
                'insider_trades': [...],
                'stocks': {symbol: scan_result},
                'hot_stocks': [...],  # Score > 40
                'sector_activity': {...},
            }
        """
        if verbose:
            print("\n" + "=" * 78)
            print("🔍 UNUSUAL ACTIVITY SCANNER — Institutional Footprint Detector")
            print(f"   {datetime.now().strftime('%Y-%m-%d %H:%M IST')}")
            print(f"   Scanning {len(symbols)} stocks...")
            print("=" * 78)

        # --- Market-Level Data ---
        if verbose:
            print("\n  📊 Fetching market-level institutional data...")

        fii_dii = self.nse_scraper.fetch_fii_dii_data()
        bulk_deals = self.nse_scraper.fetch_bulk_block_deals()
        insider_trades = self.nse_scraper.fetch_insider_trades()

        if verbose and fii_dii['available']:
            fii_icon = "🟢" if fii_dii['fii_net'] > 0 else "🔴"
            dii_icon = "🟢" if fii_dii['dii_net'] > 0 else "🔴"
            print(f"  {fii_icon} FII: ₹{fii_dii['fii_net']:+,.0f} Cr  "
                  f"(Buy: ₹{fii_dii['fii_buy']:,.0f} | Sell: ₹{fii_dii['fii_sell']:,.0f})")
            print(f"  {dii_icon} DII: ₹{fii_dii['dii_net']:+,.0f} Cr  "
                  f"(Buy: ₹{fii_dii['dii_buy']:,.0f} | Sell: ₹{fii_dii['dii_sell']:,.0f})")
            print(f"  Flow Signal: {fii_dii['flow_signal']}")

        if verbose and bulk_deals:
            print(f"\n  📦 BULK/BLOCK DEALS TODAY: {len(bulk_deals)}")
            for d in bulk_deals[:10]:
                action_icon = "🟢" if d['action'] == 'Buy' else "🔴"
                print(f"  {action_icon} [{d['type']}] {d['symbol']:12s} "
                      f"{d['action']:4s} {d['quantity']:>10,} @ ₹{d['price']:,.2f}  "
                      f"by {d['client'][:40]}")

        if verbose and insider_trades:
            print(f"\n  🏢 INSIDER TRADES (7d): {len(insider_trades)}")
            for t in insider_trades[:10]:
                act_icon = "🟢" if 'Acquisition' in str(t.get('action', '')) else "🔴"
                print(f"  {act_icon} {t['symbol']:12s} {t['category'][:20]:20s} "
                      f"{t.get('action', '?'):15s} {t['person'][:30]}")

        # --- Scan Each Stock ---
        if verbose:
            print(f"\n  🔬 Scanning individual stocks...")
            print(f"  {'─' * 70}")

        stock_results = {}
        hot_stocks = []
        sector_activity = defaultdict(lambda: {'scores': [], 'signals': []})

        for i, sym in enumerate(symbols):
            try:
                df = stock_data.get(sym) if stock_data else None
                result = self.scan_stock(sym, df)
                stock_results[sym] = result

                # Track hot stocks
                if result['institutional_score'] >= 35:
                    hot_stocks.append(result)
                elif result['institutional_score'] >= 25:
                    hot_stocks.append(result)  # "Warm" — worth watching

                # Sector aggregation
                sec = result['sector']
                sector_activity[sec]['scores'].append(result['institutional_score'])
                sector_activity[sec]['signals'].append(result['signal'])

                if verbose and (i + 1) % 10 == 0:
                    print(f"  ... scanned {i+1}/{len(symbols)}", end='\r')

            except Exception as e:
                stock_results[sym] = {
                    'symbol': sym.replace('.NS', ''),
                    'institutional_score': 0, 'signal': 'ERROR',
                    'alerts': [str(e)], 'risk_adjustment': 1.0,
                }

        # Boost scores for stocks with bulk/block deals
        deal_symbols = {d['symbol'] for d in bulk_deals}
        for sym, res in stock_results.items():
            clean = sym.replace('.NS', '')
            if clean in deal_symbols:
                res['institutional_score'] = min(100, res['institutional_score'] + WEIGHTS['bulk_block_deals'])
                res['alerts'].append('📦 BULK/BLOCK deal today')
                if res['institutional_score'] >= 25 and res not in hot_stocks:
                    hot_stocks.append(res)

        # Boost for insider trades
        insider_symbols = {t['symbol'] for t in insider_trades
                          if 'Acquisition' in str(t.get('action', ''))}
        for sym, res in stock_results.items():
            clean = sym.replace('.NS', '')
            if clean in insider_symbols:
                res['institutional_score'] = min(100, res['institutional_score'] + WEIGHTS['insider_trades'])
                res['alerts'].append('🏢 Insider BUYING detected')
                if res['institutional_score'] >= 25 and res not in hot_stocks:
                    hot_stocks.append(res)

        # FII/DII flow adjustment
        fii_score_adj = 0
        if fii_dii.get('flow_signal') == 'STRONG_BULLISH':
            fii_score_adj = WEIGHTS['fii_dii_flow']
        elif fii_dii.get('flow_signal') in ('FII_BULLISH', 'DII_SUPPORT'):
            fii_score_adj = WEIGHTS['fii_dii_flow'] * 0.5
        elif fii_dii.get('flow_signal') == 'STRONG_BEARISH':
            fii_score_adj = -WEIGHTS['fii_dii_flow']

        # Apply FII/DII as global overlay
        for res in stock_results.values():
            res['institutional_score'] = min(100, max(0,
                res['institutional_score'] + fii_score_adj))

        # Sort hot stocks
        hot_stocks.sort(key=lambda x: -x['institutional_score'])

        # --- Print Report ---
        if verbose:
            self._print_report(hot_stocks, stock_results, sector_activity, fii_dii)

        # Compute sector averages
        sector_summary = {}
        for sec, data in sector_activity.items():
            if data['scores']:
                sector_summary[sec] = {
                    'avg_score': round(np.mean(data['scores']), 1),
                    'max_score': round(max(data['scores']), 1),
                    'accumulation_count': sum(1 for s in data['signals'] if 'ACCUMULATION' in s),
                    'distribution_count': sum(1 for s in data['signals'] if s == 'DISTRIBUTION'),
                }

        return {
            'timestamp': datetime.now().isoformat(),
            'stocks_scanned': len(symbols),
            'fii_dii': fii_dii,
            'bulk_deals': bulk_deals,
            'insider_trades': insider_trades,
            'stocks': stock_results,
            'hot_stocks': [{'symbol': h['symbol'], 'score': h['institutional_score'],
                           'signal': h['signal']} for h in hot_stocks[:20]],
            'sector_activity': sector_summary,
            'fii_score_adjustment': fii_score_adj,
        }

    def _print_report(self, hot_stocks, all_results, sector_activity, fii_dii):
        """Pretty-print the scan results."""

        # Hot stocks table
        if hot_stocks:
            print(f"\n  🔥 STOCKS WITH INSTITUTIONAL ACTIVITY (Score ≥ 25)")
            print(f"  {'─' * 70}")
            print(f"  {'Stock':<12} {'Score':>5} {'Signal':<22} {'Vol':>5} {'Del%':>5} "
                  f"{'PCR':>5} {'CMF':>6} {'Divergence':<18}")
            print(f"  {'─' * 70}")

            for r in hot_stocks[:20]:
                score_icon = "🔴" if r['institutional_score'] >= 55 else \
                             "🟠" if r['institutional_score'] >= 40 else "🟡"

                vol_r = r.get('volume', {}).get('volume_ratio', 0)
                del_p = r.get('volume', {}).get('delivery_pct', 0)
                pcr = r.get('options', {}).get('pcr', 0)
                cmf = r.get('accumulation', {}).get('chaikin_money_flow', 0)
                div = r.get('divergence', {}).get('divergence_type', 'NONE')

                print(f"  {r['symbol']:<12} {score_icon}{r['institutional_score']:>4.0f} "
                      f"{r['signal']:<22} {vol_r:>5.1f}x {del_p:>4.0f}% "
                      f"{pcr:>5.2f} {cmf:>+6.3f} {div:<18}")

                # Print alerts for this stock
                for alert in r.get('alerts', [])[:2]:
                    print(f"  {'':12} └─ {alert}")

        else:
            print(f"\n  ⚪ No stocks with notable activity detected (all scores < 25)")

        # Sector summary
        print(f"\n  📊 SECTOR ACTIVITY SUMMARY")
        print(f"  {'─' * 50}")
        for sec, data in sorted(sector_activity.items()):
            scores = data['scores']
            if scores:
                avg = np.mean(scores)
                acc = sum(1 for s in data['signals'] if 'ACCUMULATION' in s)
                dist = sum(1 for s in data['signals'] if s == 'DISTRIBUTION')
                icon = "🟢" if acc > dist else "🔴" if dist > acc else "⚪"
                print(f"  {icon} {sec:<12} avg={avg:>5.1f}  "
                      f"accumulation={acc}  distribution={dist}")

        # Summary
        total = len(all_results)
        hot = len([r for r in all_results.values() if r.get('institutional_score', 0) >= 25])
        acc = len([r for r in all_results.values() if 'ACCUMULATION' in r.get('signal', '')])
        dist = len([r for r in all_results.values() if r.get('signal') == 'DISTRIBUTION'])

        print(f"\n  ── Summary ──")
        print(f"  Scanned: {total} stocks")
        print(f"  Active (score≥25): {hot}")
        print(f"  Accumulation: {acc}  |  Distribution: {dist}  |  Neutral: {total-acc-dist}")
        if fii_dii.get('available'):
            print(f"  FII/DII Flow: {fii_dii['flow_signal']}")
        print("=" * 78)


# ============================================================
# INTEGRATION HELPER — for daily_signals_v2.py
# ============================================================

def get_stock_activity_score(scanner_report: Dict, symbol: str) -> Tuple[float, str, float]:
    """
    Quick lookup for a single stock from scanner report.

    Returns: (score, signal, risk_adjustment)
    """
    clean = symbol.replace('.NS', '')
    stocks = scanner_report.get('stocks', {})

    # Try both forms
    result = stocks.get(symbol) or stocks.get(clean + '.NS') or stocks.get(clean)

    if result:
        return (
            result.get('institutional_score', 0),
            result.get('signal', 'NEUTRAL'),
            result.get('risk_adjustment', 1.0),
        )
    return (0, 'NOT_SCANNED', 1.0)


# ============================================================
# MAIN — Standalone execution
# ============================================================

if __name__ == '__main__':
    import sys

    # Stock universes
    NIFTY50 = [
        'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
        'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'BAJFINANCE.NS', 'ITC.NS',
        'KOTAKBANK.NS', 'LT.NS', 'AXISBANK.NS', 'ASIANPAINT.NS', 'MARUTI.NS',
        'SUNPHARMA.NS', 'WIPRO.NS', 'HCLTECH.NS', 'NTPC.NS', 'POWERGRID.NS',
        'TITAN.NS', 'ULTRACEMCO.NS', 'ADANIENT.NS', 'NESTLEIND.NS', 'M&M.NS',
        'BAJAJFINSV.NS', 'DRREDDY.NS', 'CIPLA.NS', 'APOLLOHOSP.NS', 'TATASTEEL.NS',
        'JSWSTEEL.NS', 'ONGC.NS', 'COALINDIA.NS', 'TECHM.NS',
    ]

    NIFTY_NEXT50 = [
        'ADANIPORTS.NS', 'ADANIGREEN.NS', 'AMBUJACEM.NS', 'BANKBARODA.NS',
        'BERGEPAINT.NS', 'BOSCHLTD.NS', 'BRITANNIA.NS', 'CHOLAFIN.NS',
        'COLPAL.NS', 'DABUR.NS', 'DLF.NS', 'EICHERMOT.NS',
        'GAIL.NS', 'GODREJCP.NS', 'GRASIM.NS', 'HAL.NS',
        'HDFCAMC.NS', 'HEROMOTOCO.NS', 'HINDALCO.NS', 'HINDPETRO.NS',
        'ICICIPRULI.NS', 'ICICIGI.NS', 'INDHOTEL.NS', 'INDUSINDBK.NS',
        'IOC.NS', 'IRCTC.NS', 'JINDALSTEL.NS', 'JSWENERGY.NS',
        'LTIM.NS', 'LUPIN.NS', 'MARICO.NS', 'MAXHEALTH.NS',
        'MCDOWELL-N.NS', 'MOTHERSON.NS', 'NAUKRI.NS', 'NHPC.NS',
        'NMDC.NS', 'OBEROIRLTY.NS', 'OFSS.NS', 'PEL.NS',
        'PERSISTENT.NS', 'PIDILITIND.NS', 'PNB.NS', 'POLYCAB.NS',
        'RECLTD.NS', 'SBICARD.NS', 'SBILIFE.NS', 'SHREECEM.NS',
        'SIEMENS.NS', 'TATACONSUM.NS', 'TATAPOWER.NS', 'TATAMOTORS.NS',
        'TORNTPHARM.NS', 'TRENT.NS', 'VEDL.NS', 'ZYDUSLIFE.NS',
        # Actual NIFTY Next 50 constituents
        'ABB.NS', 'BEL.NS', 'PETRONET.NS', 'HAVELLS.NS', 'GODREJPROP.NS',
        'TVSMOTOR.NS', 'DIVISLAB.NS', 'IRFC.NS', 'IGL.NS', 'MUTHOOTFIN.NS',
        'PFC.NS', 'INDUSTOWER.NS', 'JUBLFOOD.NS', 'PAGEIND.NS',
    ]

    NIFTY_100 = list(set(NIFTY50 + NIFTY_NEXT50))

    MIDCAP = [
        'ACC.NS', 'AUROPHARMA.NS', 'BALKRISIND.NS',
        'BANDHANBNK.NS', 'BHEL.NS', 'BIOCON.NS',
        'CANBK.NS', 'CONCOR.NS', 'COFORGE.NS', 'CROMPTON.NS',
        'CUMMINSIND.NS', 'DEEPAKNTR.NS', 'DELHIVERY.NS',
        'DIXON.NS', 'ESCORTS.NS', 'EXIDEIND.NS', 'FEDERALBNK.NS',
        'FORTIS.NS', 'GLENMARK.NS', 'GMRINFRA.NS',
        'IDFCFIRSTB.NS', 'IPCA.NS', 'LAURUSLABS.NS',
        'LICHSGFIN.NS', 'LTF.NS', 'LTTS.NS', 'MANAPPURAM.NS',
        'MFSL.NS', 'MGL.NS', 'MPHASIS.NS',
        'NATIONALUM.NS', 'NAVINFLUOR.NS',
        'PIIND.NS', 'PHOENIXLTD.NS', 'PRESTIGE.NS',
        'PVRINOX.NS', 'RAMCOCEM.NS', 'SAIL.NS', 'SOLARINDS.NS',
        'SRF.NS', 'SUNDARMFIN.NS', 'SYNGENE.NS', 'TATACHEM.NS',
        'TATAELXSI.NS', 'TATACOMM.NS', 'THERMAX.NS', 'TORNTPOWER.NS',
        'UBL.NS', 'UNIONBANK.NS', 'VOLTAS.NS',
    ]

    FULL_UNIVERSE = list(set(NIFTY_100 + MIDCAP))

    # Select universe
    if '--nifty50' in sys.argv:
        scan_list = NIFTY50
        scan_label = 'NIFTY 50'
    elif '--full' in sys.argv:
        scan_list = FULL_UNIVERSE
        scan_label = f'FULL {len(FULL_UNIVERSE)} (NIFTY100 + MIDCAP)'
    else:
        # Default: NIFTY 100
        scan_list = NIFTY_100
        scan_label = f'NIFTY 100 ({len(NIFTY_100)} stocks)'

    print(f"  Scan universe: {scan_label}")

    scanner = UnusualActivityScanner()
    report = scanner.scan_all(scan_list, verbose=True)

    # Save report
    os.makedirs('daily_output', exist_ok=True)
    ds = datetime.now().strftime('%Y%m%d_%H%M')
    outfile = f'daily_output/unusual_activity_{ds}.json'

    save_data = {
        'timestamp': report['timestamp'],
        'stocks_scanned': report['stocks_scanned'],
        'fii_dii': report['fii_dii'],
        'hot_stocks': report['hot_stocks'],
        'sector_activity': report['sector_activity'],
        'bulk_deals_count': len(report['bulk_deals']),
        'insider_trades_count': len(report['insider_trades']),
    }
    with open(outfile, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"\n💾 Report saved: {outfile}")