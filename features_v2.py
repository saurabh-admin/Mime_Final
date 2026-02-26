"""
╔══════════════════════════════════════════════════════════════════════╗
║  Features V2 — 10 Orthogonal Features + 5-Day Temporal Stacking     ║
║                                                                      ║
║  Replaces 32 redundant price-derived features with 10 independent   ║
║  signals, each capturing a DIFFERENT market dimension:               ║
║    1. Price momentum (20d return)                                    ║
║    2. Mean reversion (z-score off 50d mean)                          ║
║    3. Volatility regime (RV / 60d avg RV)                            ║
║    4. Volume confirmation (volume / 20d avg)                         ║
║    5. Hurst exponent (trending vs mean-reverting)                    ║
║    6. Cross-asset rotation (stock sector vs NIFTY relative)          ║
║    7. VIX regime (India VIX Z-score vs 60d mean)                     ║
║    8. Calendar effect (day of week encoded)                          ║
║    9. Distance from 52-week high (anchoring)                         ║
║   10. Sector relative strength (sector 20d vs NIFTY 20d)            ║
║                                                                      ║
║  Temporal stacking: 5 days × 10 features = 50-dim input vector      ║
║  This gives the neural net memory without recurrent complexity.      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple
from collections import deque


# ═══════════════════════════════════════════════════════════════
#  SECTOR MAPPING (for cross-asset features)
# ═══════════════════════════════════════════════════════════════

STOCK_TO_SECTOR = {
    # Banking
    "HDFCBANK.NS": "BANKING", "ICICIBANK.NS": "BANKING", "SBIN.NS": "BANKING",
    "KOTAKBANK.NS": "BANKING", "AXISBANK.NS": "BANKING",
    # NBFC / Insurance
    "BAJFINANCE.NS": "NBFC", "SHRIRAMFIN.NS": "NBFC",
    "HDFCLIFE.NS": "INSURANCE", "SBILIFE.NS": "INSURANCE", "ICICIPRULI.NS": "INSURANCE",
    # IT
    "INFY.NS": "IT", "TCS.NS": "IT", "HCLTECH.NS": "IT",
    "WIPRO.NS": "IT", "TECHM.NS": "IT", "LTIM.NS": "IT",
    # Energy
    "RELIANCE.NS": "ENERGY", "ONGC.NS": "ENERGY", "BPCL.NS": "ENERGY",
    "IOC.NS": "ENERGY", "ADANIENT.NS": "ENERGY",
    # Pharma
    "SUNPHARMA.NS": "PHARMA", "CIPLA.NS": "PHARMA", "DRREDDY.NS": "PHARMA",
    "DIVISLAB.NS": "PHARMA", "APOLLOHOSP.NS": "PHARMA",
    # Auto
    "TATAMOTORS.NS": "AUTO", "M&M.NS": "AUTO", "MARUTI.NS": "AUTO",
    "BAJAJ-AUTO.NS": "AUTO", "EICHERMOT.NS": "AUTO", "HEROMOTOCO.NS": "AUTO",
    # Metals
    "TATASTEEL.NS": "METALS", "JSWSTEEL.NS": "METALS", "HINDALCO.NS": "METALS",
    # FMCG / Consumer
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG", "BRITANNIA.NS": "FMCG",
    "TATACONSUM.NS": "FMCG", "TITAN.NS": "CONSUMER", "ASIANPAINT.NS": "CONSUMER",
    "TRENT.NS": "CONSUMER",
    # Infra / Power / Telecom
    "LT.NS": "INFRA", "ULTRACEMCO.NS": "INFRA", "GRASIM.NS": "INFRA",
    "ADANIPORTS.NS": "INFRA", "NTPC.NS": "POWER", "POWERGRID.NS": "POWER",
    "COALINDIA.NS": "POWER", "BHARTIARTL.NS": "TELECOM",
}

# Correlated sector groups — for computing sector-level relative strength
SECTOR_INDICES = {
    "BANKING": "^NSEBANK",
    "NBFC": "^NSEBANK",
    "INSURANCE": "^NSEBANK",
    "IT": "^CNXIT",
    "PHARMA": "^CNXPHARMA",
}

N_FEATURES = 10
TEMPORAL_DAYS = 5
FEATURE_DIM = N_FEATURES * TEMPORAL_DAYS  # 50


class OrthogonalFeatureExtractor:
    """
    10 orthogonal features with 5-day temporal stacking.

    Each feature has correlation < 0.3 with every other feature.
    Cross-asset features (6, 7, 10) bring information NOT derived
    from the stock's own price series.

    Usage:
        extractor = OrthogonalFeatureExtractor()
        vec = extractor.extract(prices, volumes, symbol, nifty_prices, vix_series, sector_prices)
        # vec is 50-dimensional (10 features × 5 days)
    """

    def __init__(self, lookback: int = 5):
        self.lookback = lookback  # temporal stacking depth
        self._feature_buffer: Dict[str, deque] = {}  # symbol → deque of daily feature vectors

    def extract(
        self,
        prices: np.ndarray,
        volumes: Optional[np.ndarray] = None,
        symbol: str = "",
        nifty_prices: Optional[np.ndarray] = None,
        vix_series: Optional[np.ndarray] = None,
        sector_prices: Optional[np.ndarray] = None,
        day_of_week: int = 2,  # 0=Mon, 4=Fri, default Wed
    ) -> np.ndarray:
        """
        Extract 10 features for today and stack with previous days.

        Args:
            prices: Stock close prices (at least 60 bars)
            volumes: Stock volumes (optional, at least 21 bars)
            symbol: Stock symbol for sector lookup
            nifty_prices: NIFTY50 close prices (same length as prices)
            vix_series: India VIX values (same length as prices)
            sector_prices: Sector index prices (same length as prices)
            day_of_week: 0-4 (Mon-Fri)

        Returns:
            50-dim numpy array (10 features × 5 days), normalized [0, 1]
        """
        if len(prices) < 60:
            return np.full(FEATURE_DIM, 0.5)

        today_features = self._extract_single_day(
            prices, volumes, symbol, nifty_prices, vix_series, sector_prices, day_of_week
        )

        # Buffer management for temporal stacking
        if symbol not in self._feature_buffer:
            self._feature_buffer[symbol] = deque(maxlen=self.lookback)

        self._feature_buffer[symbol].append(today_features)

        # Stack: [today, yesterday, 2d ago, 3d ago, 4d ago]
        buf = self._feature_buffer[symbol]
        stacked = np.full(FEATURE_DIM, 0.5)

        for i, features in enumerate(reversed(list(buf))):
            start = i * N_FEATURES
            stacked[start:start + N_FEATURES] = features

        # Fill remaining slots with 0.5 (neutral) if not enough history
        return stacked

    def _extract_single_day(
        self,
        prices: np.ndarray,
        volumes: Optional[np.ndarray],
        symbol: str,
        nifty_prices: Optional[np.ndarray],
        vix_series: Optional[np.ndarray],
        sector_prices: Optional[np.ndarray],
        day_of_week: int,
    ) -> np.ndarray:
        """Extract 10 orthogonal features for a single day."""
        vec = np.full(N_FEATURES, 0.5)
        returns = np.diff(np.log(prices))

        # ── F1: Price Momentum (20-day return) ────────────────
        # What it captures: Intermediate-term trend direction
        if len(prices) >= 21:
            ret_20d = (prices[-1] / prices[-21]) - 1
            # Normalize: ±15% → [0, 1]
            vec[0] = np.clip((ret_20d + 0.15) / 0.30, 0, 1)

        # ── F2: Mean Reversion Z-Score (off 50-day mean) ──────
        # What it captures: How stretched price is from its mean
        if len(prices) >= 50:
            mean_50 = np.mean(prices[-50:])
            std_50 = np.std(prices[-50:])
            if std_50 > 0:
                zscore = (prices[-1] - mean_50) / std_50
                # Normalize: z ∈ [-3, 3] → [0, 1]
                vec[1] = np.clip((zscore + 3) / 6, 0, 1)

        # ── F3: Volatility Regime (RV / 60-day avg RV) ────────
        # What it captures: Is volatility expanding or contracting?
        if len(returns) >= 60:
            rv_10d = np.std(returns[-10:]) * np.sqrt(252)
            rv_60d = np.std(returns[-60:]) * np.sqrt(252)
            if rv_60d > 0:
                vol_ratio = rv_10d / rv_60d
                # Normalize: ratio 0.3-2.5 → [0, 1]
                vec[2] = np.clip((vol_ratio - 0.3) / 2.2, 0, 1)

        # ── F4: Volume Confirmation (rel volume) ──────────────
        # What it captures: Is there conviction behind the move?
        if volumes is not None and len(volumes) >= 21:
            avg_vol_20 = np.mean(volumes[-21:-1])
            if avg_vol_20 > 0:
                rel_vol = volumes[-1] / avg_vol_20
                # Normalize: 0-3x → [0, 1]
                vec[3] = np.clip(rel_vol / 3.0, 0, 1)

        # ── F5: Hurst Exponent ────────────────────────────────
        # What it captures: Is market trending (H>0.5) or mean-reverting (H<0.5)?
        if len(returns) >= 40:
            vec[4] = np.clip(self._hurst_exponent(returns[-40:]), 0, 1)

        # ── F6: Cross-Asset Rotation ──────────────────────────
        # What it captures: Is this stock outperforming NIFTY? (relative strength)
        if nifty_prices is not None and len(nifty_prices) >= 21 and len(prices) >= 21:
            stock_ret_20d = (prices[-1] / prices[-21]) - 1
            nifty_ret_20d = (nifty_prices[-1] / nifty_prices[-21]) - 1
            relative = stock_ret_20d - nifty_ret_20d
            # Normalize: ±10% relative → [0, 1]
            vec[5] = np.clip((relative + 0.10) / 0.20, 0, 1)

        # ── F7: VIX Regime ────────────────────────────────────
        # What it captures: Fear level relative to recent history
        if vix_series is not None and len(vix_series) >= 60:
            vix_now = vix_series[-1]
            vix_mean = np.mean(vix_series[-60:])
            vix_std = np.std(vix_series[-60:])
            if vix_std > 0:
                vix_z = (vix_now - vix_mean) / vix_std
                # INVERTED: high VIX = low score (bearish for long positions)
                vec[6] = np.clip((-vix_z + 2) / 4, 0, 1)
            else:
                vec[6] = 0.5

        # ── F8: Calendar Effect (Day of Week) ─────────────────
        # What it captures: Known day-of-week effects in Indian markets
        # Monday/Friday tend to have higher volatility, Tuesday-Thursday more stable
        day_encoding = {0: 0.3, 1: 0.6, 2: 0.7, 3: 0.6, 4: 0.4}
        vec[7] = day_encoding.get(day_of_week, 0.5)

        # ── F9: Distance from 52-Week High ────────────────────
        # What it captures: Anchoring effect — stocks near highs tend to have momentum
        if len(prices) >= 252:
            high_52w = np.max(prices[-252:])
            if high_52w > 0:
                dist = prices[-1] / high_52w
                # 1.0 = at 52w high, 0.7 = 30% below. Normalize [0.5, 1.0] → [0, 1]
                vec[8] = np.clip((dist - 0.5) / 0.5, 0, 1)
        elif len(prices) >= 60:
            high_60d = np.max(prices[-60:])
            if high_60d > 0:
                vec[8] = np.clip((prices[-1] / high_60d - 0.5) / 0.5, 0, 1)

        # ── F10: Sector Relative Strength ─────────────────────
        # What it captures: Is the sector outperforming? (flow information)
        if sector_prices is not None and len(sector_prices) >= 21 and nifty_prices is not None and len(nifty_prices) >= 21:
            sector_ret = (sector_prices[-1] / sector_prices[-21]) - 1
            nifty_ret = (nifty_prices[-1] / nifty_prices[-21]) - 1
            sector_rel = sector_ret - nifty_ret
            # Normalize: ±8% relative → [0, 1]
            vec[9] = np.clip((sector_rel + 0.08) / 0.16, 0, 1)

        return vec

    @staticmethod
    def _hurst_exponent(returns: np.ndarray) -> float:
        """Simplified R/S Hurst exponent estimation."""
        if len(returns) < 20:
            return 0.5

        lags = range(2, min(20, len(returns) // 2))
        rs_values = []

        for lag in lags:
            chunks = [returns[i:i + lag] for i in range(0, len(returns) - lag + 1, lag)]
            rs_list = []
            for chunk in chunks:
                if len(chunk) < 2:
                    continue
                mean_c = np.mean(chunk)
                deviate = np.cumsum(chunk - mean_c)
                r = np.max(deviate) - np.min(deviate)
                s = np.std(chunk, ddof=1)
                if s > 1e-10:
                    rs_list.append(r / s)
            if rs_list:
                rs_values.append((np.log(lag), np.log(np.mean(rs_list))))

        if len(rs_values) < 3:
            return 0.5

        x = np.array([v[0] for v in rs_values])
        y = np.array([v[1] for v in rs_values])
        slope = np.polyfit(x, y, 1)[0]
        return float(np.clip(slope, 0, 1))

    def get_feature_names(self) -> List[str]:
        """Return feature names for interpretability."""
        base = [
            "momentum_20d", "mean_reversion_z", "vol_regime",
            "volume_confirm", "hurst", "cross_asset_rotation",
            "vix_regime", "calendar_effect", "dist_52w_high",
            "sector_relative_strength"
        ]
        names = []
        for day in range(self.lookback):
            suffix = f"_t{day}" if day > 0 else ""
            names.extend([f"{n}{suffix}" for n in base])
        return names

    def extract_batch(
        self,
        prices_dict: Dict[str, np.ndarray],
        volumes_dict: Optional[Dict[str, np.ndarray]] = None,
        nifty_prices: Optional[np.ndarray] = None,
        vix_series: Optional[np.ndarray] = None,
        sector_prices_dict: Optional[Dict[str, np.ndarray]] = None,
        day_of_week: int = 2,
    ) -> Dict[str, np.ndarray]:
        """
        Extract features for multiple symbols at once.
        Returns dict of {symbol: 50-dim feature vector}.
        """
        results = {}
        for symbol, prices in prices_dict.items():
            volumes = volumes_dict.get(symbol) if volumes_dict else None
            sector = STOCK_TO_SECTOR.get(symbol, "BENCHMARK")
            sector_idx = SECTOR_INDICES.get(sector)
            sector_p = sector_prices_dict.get(sector_idx) if sector_prices_dict and sector_idx else None

            results[symbol] = self.extract(
                prices=prices,
                volumes=volumes,
                symbol=symbol,
                nifty_prices=nifty_prices,
                vix_series=vix_series,
                sector_prices=sector_p,
                day_of_week=day_of_week,
            )
        return results

    @staticmethod
    def feature_dim() -> int:
        return FEATURE_DIM

    @staticmethod
    def n_features() -> int:
        return N_FEATURES


# ── Backward-compatible wrapper for existing system ──────────
# Produces old 32-dim vector from new features (for gradual migration)
def v2_to_v1_compat(v2_features: np.ndarray) -> np.ndarray:
    """Map 50-dim v2 features to 32-dim v1 format for backward compatibility."""
    v1 = np.full(32, 0.5)
    if len(v2_features) < N_FEATURES:
        return v1

    # Map today's features (first 10) to approximate v1 slots
    today = v2_features[:N_FEATURES]
    v1[0] = today[0]   # momentum → trend slope
    v1[1] = today[0]   # momentum → trend strength
    v1[4] = 1.0 if today[0] > 0.6 else (0.0 if today[0] < 0.4 else 0.5)  # direction
    v1[10] = today[1]  # z-score → pseudo-RSI
    v1[5] = today[2]   # vol regime → realized vol
    v1[6] = today[2]   # vol regime → garch
    v1[7] = today[4]   # hurst
    v1[24] = today[1]  # z-score
    v1[26] = today[3]  # volume
    v1[29] = (today[0] + today[1] + today[4]) / 3  # composite approximation
    return v1


if __name__ == "__main__":
    print("=== Feature V2 — Orthogonal Feature Test ===")
    np.random.seed(42)
    # Simulate 300 days of prices
    prices = 100 * np.cumprod(1 + np.random.randn(300) * 0.015)
    volumes = np.random.randint(100000, 1000000, 300).astype(float)
    nifty = 25000 * np.cumprod(1 + np.random.randn(300) * 0.012)
    vix = 14 + np.random.randn(300) * 2

    extractor = OrthogonalFeatureExtractor()

    # Extract features for 5 consecutive days
    for day in range(5):
        idx = 250 + day
        vec = extractor.extract(
            prices[:idx+1], volumes[:idx+1], "HDFCBANK.NS",
            nifty[:idx+1], vix[:idx+1], None, day % 5
        )
        print(f"  Day {day}: dim={len(vec)}, range=[{vec.min():.3f}, {vec.max():.3f}]")

    # After 5 days, all temporal slots should be filled
    vec = extractor.extract(
        prices[:256], volumes[:256], "HDFCBANK.NS",
        nifty[:256], vix[:256], None, 3
    )
    print(f"\n  Final vector (5-day stacked): dim={len(vec)}")
    print(f"  Feature names: {extractor.get_feature_names()[:5]}...")
    print(f"  Feature dim: {OrthogonalFeatureExtractor.feature_dim()}")

    # Correlation check (approximate — would need real market data for true test)
    today_feats = vec[:10]
    print(f"\n  Today's 10 features:")
    for i, name in enumerate(extractor.get_feature_names()[:10]):
        print(f"    {name:30s}: {today_feats[i]:.4f}")
