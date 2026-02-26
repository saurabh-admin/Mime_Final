"""
╔══════════════════════════════════════════════════════════════╗
║  Quant Integration — Bridges quant_engine to signal systems ║
║  Extracts actionable features from 73 mathematical models   ║
║  Feeds into: Aether scoring, Core Nexus features, Backtest  ║
╚══════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
from scipy import stats
from config import TRADING_DAYS, RISK_FREE_RATE, GARCH_WINDOW

# Import from the existing quant engine
try:
    from quant_engine import QuantEngine
    HAS_QUANT_ENGINE = True
except ImportError:
    HAS_QUANT_ENGINE = False
    print("[QuantIntegration] quant_engine.py not found — using standalone math")


class QuantFeatureExtractor:
    """
    Runs selected models from quant_engine and returns a standardized
    feature dict that other modules can consume.

    Designed to be fast enough for live signal generation (~100ms).
    Only runs the models that matter for trading signals.
    """

    def __init__(self):
        self._last_features = {}

    def extract_all(self, prices: np.ndarray, volumes: np.ndarray = None) -> dict:
        """
        Extract all quant features from price series.

        Returns dict with keys:
            - trend: {direction, strength, kalman_slope}
            - volatility: {garch_forecast, realized, hurst, regime}
            - momentum: {rsi, macd_signal, bollinger_position}
            - risk: {var_95, cvar_95, tail_index, max_drawdown}
            - regime: {state, bull_prob, bear_prob}
            - mean_reversion: {halflife, zscore, ornstein_uhlenbeck}
        """
        if len(prices) < 50:
            return self._default_features()

        returns = np.diff(np.log(prices))

        features = {}
        features["trend"] = self._trend_features(prices, returns)
        features["volatility"] = self._volatility_features(prices, returns)
        features["momentum"] = self._momentum_features(prices, returns)
        features["risk"] = self._risk_features(returns)
        features["regime"] = self._regime_features(returns)
        features["mean_reversion"] = self._mean_reversion_features(prices, returns)

        if volumes is not None and len(volumes) > 20:
            features["volume"] = self._volume_features(volumes, prices)
        else:
            features["volume"] = {"rel_volume": 1.0, "volume_trend": 0.0, "obv_slope": 0.0}

        # Composite signal score (0-100)
        features["composite_score"] = self._composite_score(features)

        self._last_features = features
        return features

    # ── Trend Features ───────────────────────────────────────

    def _trend_features(self, prices: np.ndarray, returns: np.ndarray) -> dict:
        """Kalman filter trend + linear regression slope."""
        n = len(prices)

        # Simple Kalman smoother for trend
        kalman_price = self._kalman_smooth(prices)
        kalman_slope = (kalman_price[-1] - kalman_price[-5]) / kalman_price[-5] if n > 5 else 0

        # Linear regression slope over last 20 bars
        window = min(20, n)
        x = np.arange(window)
        y = prices[-window:]
        slope, intercept, r_val, _, _ = stats.linregress(x, y)
        norm_slope = slope / prices[-1]  # Normalized slope

        # Trend strength: R² of the regression
        trend_strength = r_val ** 2

        # Direction
        if norm_slope > 0.001 and trend_strength > 0.3:
            direction = "UPTREND"
        elif norm_slope < -0.001 and trend_strength > 0.3:
            direction = "DOWNTREND"
        else:
            direction = "SIDEWAYS"

        # Moving average alignment (5, 10, 20)
        ma5 = np.mean(prices[-5:]) if n >= 5 else prices[-1]
        ma10 = np.mean(prices[-10:]) if n >= 10 else prices[-1]
        ma20 = np.mean(prices[-20:]) if n >= 20 else prices[-1]
        ma_aligned = 1.0 if ma5 > ma10 > ma20 else (-1.0 if ma5 < ma10 < ma20 else 0.0)

        return {
            "direction": direction,
            "strength": round(trend_strength, 4),
            "kalman_slope": round(kalman_slope, 6),
            "regression_slope": round(norm_slope, 6),
            "r_squared": round(trend_strength, 4),
            "ma_alignment": ma_aligned,
        }

    def _kalman_smooth(self, prices: np.ndarray) -> np.ndarray:
        """1D Kalman filter for price smoothing."""
        n = len(prices)
        x = prices[0]
        P = 1.0
        Q = 0.01   # Process noise
        R = 0.1    # Measurement noise
        smoothed = np.zeros(n)

        for i in range(n):
            # Predict
            P_pred = P + Q
            # Update
            K = P_pred / (P_pred + R)
            x = x + K * (prices[i] - x)
            P = (1 - K) * P_pred
            smoothed[i] = x

        return smoothed

    # ── Volatility Features ──────────────────────────────────

    def _volatility_features(self, prices: np.ndarray, returns: np.ndarray) -> dict:
        """GARCH forecast, realized vol, Hurst exponent."""
        # Realized volatility (annualized)
        realized_vol = np.std(returns[-20:]) * np.sqrt(TRADING_DAYS) if len(returns) >= 20 else 0.2

        # Simple GARCH(1,1) volatility forecast
        garch_vol = self._simple_garch(returns)

        # Hurst exponent via rescaled range
        hurst = self._hurst_exponent(returns)

        # Vol of vol (volatility clustering indicator)
        if len(returns) >= 60:
            rolling_vol = pd.Series(returns).rolling(10).std().dropna().values
            vol_of_vol = np.std(rolling_vol) / np.mean(rolling_vol) if np.mean(rolling_vol) > 0 else 0
        else:
            vol_of_vol = 0.0

        # Vol regime
        if garch_vol > realized_vol * 1.3:
            vol_regime = "EXPANDING"
        elif garch_vol < realized_vol * 0.7:
            vol_regime = "CONTRACTING"
        else:
            vol_regime = "STABLE"

        return {
            "realized_vol": round(realized_vol, 4),
            "garch_forecast": round(garch_vol, 4),
            "hurst": round(hurst, 4),
            "vol_of_vol": round(vol_of_vol, 4),
            "regime": vol_regime,
        }

    def _simple_garch(self, returns: np.ndarray, omega=0.00001, alpha=0.08, beta=0.90) -> float:
        """GARCH(1,1) one-step forecast."""
        if len(returns) < 10:
            return np.std(returns) * np.sqrt(TRADING_DAYS)
        sigma2 = np.var(returns)
        for r in returns[-GARCH_WINDOW:]:
            sigma2 = omega + alpha * r**2 + beta * sigma2
        return np.sqrt(sigma2 * TRADING_DAYS)

    def _hurst_exponent(self, returns: np.ndarray) -> float:
        """Hurst exponent via variance ratio method."""
        if len(returns) < 40:
            return 0.5
        lags = range(2, min(20, len(returns) // 4))
        tau = []
        for lag in lags:
            diffs = returns[lag:] - returns[:-lag]
            tau.append(np.std(diffs))

        if len(tau) < 2 or any(t <= 0 for t in tau):
            return 0.5

        try:
            log_lags = np.log(list(lags))
            log_tau = np.log(tau)
            slope, _, _, _, _ = stats.linregress(log_lags, log_tau)
            hurst = slope / 2.0
            return np.clip(hurst, 0.01, 0.99)
        except Exception:
            return 0.5

    # ── Momentum Features ────────────────────────────────────

    def _momentum_features(self, prices: np.ndarray, returns: np.ndarray) -> dict:
        """RSI, MACD, Bollinger position."""
        # RSI (14-period)
        rsi = self._compute_rsi(prices, period=14)

        # MACD
        macd_line, signal_line, histogram = self._compute_macd(prices)

        # Bollinger %B
        bb_position = self._bollinger_position(prices, period=20, k=2.0)

        # Rate of change (10-period)
        roc = (prices[-1] / prices[-11] - 1) * 100 if len(prices) > 11 else 0

        return {
            "rsi": round(rsi, 2),
            "macd_histogram": round(histogram, 4),
            "macd_signal": "BULLISH" if histogram > 0 else "BEARISH",
            "bollinger_pct_b": round(bb_position, 4),
            "roc_10": round(roc, 2),
        }

    def _compute_rsi(self, prices: np.ndarray, period: int = 14) -> float:
        if len(prices) < period + 1:
            return 50.0
        deltas = np.diff(prices[-(period + 1):])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gains) if len(gains) > 0 else 0
        avg_loss = np.mean(losses) if len(losses) > 0 else 1e-8
        rs = avg_gain / max(avg_loss, 1e-8)
        return 100 - 100 / (1 + rs)

    def _compute_macd(self, prices: np.ndarray, fast=12, slow=26, signal=9):
        if len(prices) < slow + signal:
            return 0, 0, 0
        ema_fast = self._ema(prices, fast)
        ema_slow = self._ema(prices, slow)
        macd_line = ema_fast[-1] - ema_slow[-1]
        macd_series = ema_fast[-signal:] - ema_slow[-signal:]
        signal_line = np.mean(macd_series)
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram

    def _ema(self, data: np.ndarray, period: int) -> np.ndarray:
        alpha = 2 / (period + 1)
        ema = np.zeros(len(data))
        ema[0] = data[0]
        for i in range(1, len(data)):
            ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
        return ema

    def _bollinger_position(self, prices: np.ndarray, period: int = 20, k: float = 2.0) -> float:
        if len(prices) < period:
            return 0.5
        window = prices[-period:]
        mu = np.mean(window)
        sigma = np.std(window)
        if sigma == 0:
            return 0.5
        upper = mu + k * sigma
        lower = mu - k * sigma
        pct_b = (prices[-1] - lower) / (upper - lower)
        return np.clip(pct_b, 0, 1)

    # ── Risk Features ────────────────────────────────────────

    def _risk_features(self, returns: np.ndarray) -> dict:
        """VaR, CVaR, tail index, max drawdown."""
        if len(returns) < 20:
            return {"var_95": 0.02, "cvar_95": 0.03, "tail_index": 3.0, "max_drawdown": 0.05}

        # Historical VaR & CVaR at 95%
        sorted_r = np.sort(returns)
        idx_95 = int(len(sorted_r) * 0.05)
        var_95 = -sorted_r[idx_95]
        cvar_95 = -np.mean(sorted_r[:idx_95]) if idx_95 > 0 else var_95

        # Tail index (Hill estimator)
        tail_index = self._hill_estimator(returns)

        # Max drawdown
        cum_returns = np.cumprod(1 + returns)
        rolling_max = np.maximum.accumulate(cum_returns)
        drawdowns = (rolling_max - cum_returns) / rolling_max
        max_dd = np.max(drawdowns)

        return {
            "var_95": round(var_95, 4),
            "cvar_95": round(cvar_95, 4),
            "tail_index": round(tail_index, 2),
            "max_drawdown": round(max_dd, 4),
        }

    def _hill_estimator(self, returns: np.ndarray, k: int = None) -> float:
        """Hill estimator for tail index."""
        abs_returns = np.sort(np.abs(returns))[::-1]
        if k is None:
            k = max(10, int(len(abs_returns) * 0.05))
        k = min(k, len(abs_returns) - 1)
        if k < 2 or abs_returns[k] <= 0:
            return 3.0
        log_ratios = np.log(abs_returns[:k] / abs_returns[k])
        alpha = k / np.sum(log_ratios) if np.sum(log_ratios) > 0 else 3.0
        return np.clip(alpha, 1.0, 10.0)

    # ── Regime Features ──────────────────────────────────────

    def _regime_features(self, returns: np.ndarray) -> dict:
        """HMM-style regime detection using simple threshold method."""
        if len(returns) < 60:
            return {"state": "UNKNOWN", "bull_prob": 0.5, "bear_prob": 0.5, "sideways_prob": 0.0}

        # Rolling statistics
        window = 20
        rolling_mean = np.mean(returns[-window:])
        rolling_vol = np.std(returns[-window:])
        long_vol = np.std(returns[-60:])

        # Simple regime classification
        annualized_return = rolling_mean * TRADING_DAYS
        vol_ratio = rolling_vol / long_vol if long_vol > 0 else 1.0

        if annualized_return > 0.10 and vol_ratio < 1.3:
            state = "BULL"
            bull_p, bear_p, side_p = 0.7, 0.1, 0.2
        elif annualized_return < -0.10 and vol_ratio > 0.7:
            state = "BEAR"
            bull_p, bear_p, side_p = 0.1, 0.7, 0.2
        elif vol_ratio > 1.5:
            state = "HIGH_VOL"
            bull_p, bear_p, side_p = 0.2, 0.3, 0.5
        else:
            state = "SIDEWAYS"
            bull_p, bear_p, side_p = 0.3, 0.2, 0.5

        return {
            "state": state,
            "bull_prob": round(bull_p, 2),
            "bear_prob": round(bear_p, 2),
            "sideways_prob": round(side_p, 2),
            "vol_ratio": round(vol_ratio, 2),
        }

    # ── Mean Reversion Features ──────────────────────────────

    def _mean_reversion_features(self, prices: np.ndarray, returns: np.ndarray) -> dict:
        """Ornstein-Uhlenbeck parameters and z-score."""
        if len(prices) < 30:
            return {"halflife": 999, "zscore": 0.0, "mean_reverting": False}

        # OU halflife estimation via AR(1)
        y = prices[1:]
        x = prices[:-1]
        if np.std(x) == 0:
            return {"halflife": 999, "zscore": 0.0, "mean_reverting": False}

        slope, intercept, _, _, _ = stats.linregress(x, y)
        theta = -np.log(max(slope, 0.001))
        halflife = np.log(2) / theta if theta > 0 else 999

        # Z-score from rolling mean
        window = min(int(halflife * 2), 60, len(prices))
        if window < 5:
            window = 20
        mu = np.mean(prices[-window:])
        sigma = np.std(prices[-window:])
        zscore = (prices[-1] - mu) / sigma if sigma > 0 else 0

        return {
            "halflife": round(halflife, 1),
            "zscore": round(zscore, 2),
            "ou_theta": round(theta, 4),
            "mean_reverting": halflife < 30,
        }

    # ── Volume Features ──────────────────────────────────────

    def _volume_features(self, volumes: np.ndarray, prices: np.ndarray) -> dict:
        """Volume analysis."""
        rel_vol = volumes[-1] / np.mean(volumes[-20:]) if len(volumes) >= 20 else 1.0

        # Volume trend (linear regression on last 10 bars)
        if len(volumes) >= 10:
            x = np.arange(10)
            slope, _, _, _, _ = stats.linregress(x, volumes[-10:])
            vol_trend = slope / np.mean(volumes[-10:]) if np.mean(volumes[-10:]) > 0 else 0
        else:
            vol_trend = 0.0

        # OBV slope
        if len(volumes) >= 20 and len(prices) >= 20:
            price_changes = np.diff(prices[-20:])
            obv = np.cumsum(np.where(price_changes > 0, volumes[-19:], -volumes[-19:]))
            x = np.arange(len(obv))
            obv_slope, _, _, _, _ = stats.linregress(x, obv)
        else:
            obv_slope = 0.0

        return {
            "rel_volume": round(rel_vol, 2),
            "volume_trend": round(vol_trend, 4),
            "obv_slope": round(obv_slope, 2),
            "volume_spike": rel_vol > 2.0,
        }

    # ── Composite Score ──────────────────────────────────────

    def _composite_score(self, features: dict) -> dict:
        """
        Aggregate all features into a single 0-100 directional score.
        Higher = more bullish, Lower = more bearish, ~50 = neutral.
        """
        scores = []
        weights = []

        # Trend (weight: 25%)
        trend = features.get("trend", {})
        if trend.get("direction") == "UPTREND":
            trend_score = 60 + trend.get("strength", 0) * 30
        elif trend.get("direction") == "DOWNTREND":
            trend_score = 40 - trend.get("strength", 0) * 30
        else:
            trend_score = 50
        scores.append(trend_score)
        weights.append(0.25)

        # Momentum (weight: 25%)
        mom = features.get("momentum", {})
        rsi = mom.get("rsi", 50)
        macd_h = mom.get("macd_histogram", 0)
        bb = mom.get("bollinger_pct_b", 0.5)
        mom_score = (rsi * 0.4 + (50 + np.sign(macd_h) * 20) * 0.3 + bb * 100 * 0.3)
        scores.append(np.clip(mom_score, 10, 90))
        weights.append(0.25)

        # Regime (weight: 20%)
        regime = features.get("regime", {})
        regime_score = regime.get("bull_prob", 0.5) * 80 + regime.get("bear_prob", 0.5) * 20
        scores.append(regime_score)
        weights.append(0.20)

        # Volatility (weight: 15%)
        vol = features.get("volatility", {})
        hurst = vol.get("hurst", 0.5)
        if hurst > 0.6:
            vol_score = 65  # Trending — go with it
        elif hurst < 0.4:
            vol_score = 35  # Mean reverting — contrarian
        else:
            vol_score = 50
        scores.append(vol_score)
        weights.append(0.15)

        # Risk (weight: 15%)
        risk = features.get("risk", {})
        dd = risk.get("max_drawdown", 0)
        risk_score = max(20, 70 - dd * 200)  # Penalize large drawdowns
        scores.append(risk_score)
        weights.append(0.15)

        final = np.average(scores, weights=weights)
        final = np.clip(final, 5, 95)

        if final >= 60:
            signal = "BULLISH"
        elif final <= 40:
            signal = "BEARISH"
        else:
            signal = "NEUTRAL"

        return {
            "score": round(final, 1),
            "signal": signal,
            "component_scores": {
                "trend": round(scores[0], 1),
                "momentum": round(scores[1], 1),
                "regime": round(scores[2], 1),
                "volatility": round(scores[3], 1),
                "risk": round(scores[4], 1),
            },
        }

    # ── Feature Vector for Neural Net ────────────────────────

    def to_feature_vector(self, features: dict) -> np.ndarray:
        """
        Convert feature dict to a 32-dimensional vector for Core Nexus neural net.
        All values normalized to [0, 1].
        """
        vec = np.zeros(32)

        # Trend features (0-5)
        trend = features.get("trend", {})
        vec[0] = np.clip((trend.get("regression_slope", 0) + 0.01) / 0.02, 0, 1)
        vec[1] = trend.get("strength", 0.5)
        vec[2] = (trend.get("ma_alignment", 0) + 1) / 2
        vec[3] = np.clip(trend.get("kalman_slope", 0) / 0.01 + 0.5, 0, 1)
        vec[4] = 1.0 if trend.get("direction") == "UPTREND" else (0.0 if trend.get("direction") == "DOWNTREND" else 0.5)

        # Volatility features (5-10)
        vol = features.get("volatility", {})
        vec[5] = np.clip(vol.get("realized_vol", 0.2) / 0.6, 0, 1)
        vec[6] = np.clip(vol.get("garch_forecast", 0.2) / 0.6, 0, 1)
        vec[7] = vol.get("hurst", 0.5)
        vec[8] = np.clip(vol.get("vol_of_vol", 0.5) / 2.0, 0, 1)
        vec[9] = 1.0 if vol.get("regime") == "EXPANDING" else (0.0 if vol.get("regime") == "CONTRACTING" else 0.5)

        # Momentum features (10-15)
        mom = features.get("momentum", {})
        vec[10] = mom.get("rsi", 50) / 100
        vec[11] = np.clip((mom.get("macd_histogram", 0) + 50) / 100, 0, 1)
        vec[12] = mom.get("bollinger_pct_b", 0.5)
        vec[13] = np.clip((mom.get("roc_10", 0) + 10) / 20, 0, 1)
        vec[14] = 1.0 if mom.get("macd_signal") == "BULLISH" else 0.0

        # Risk features (15-20)
        risk = features.get("risk", {})
        vec[15] = np.clip(risk.get("var_95", 0.02) / 0.05, 0, 1)
        vec[16] = np.clip(risk.get("cvar_95", 0.03) / 0.08, 0, 1)
        vec[17] = np.clip(risk.get("tail_index", 3) / 6, 0, 1)
        vec[18] = np.clip(risk.get("max_drawdown", 0.05) / 0.3, 0, 1)

        # Regime features (19-23)
        regime = features.get("regime", {})
        vec[19] = regime.get("bull_prob", 0.5)
        vec[20] = regime.get("bear_prob", 0.5)
        vec[21] = regime.get("sideways_prob", 0.5)
        vec[22] = np.clip(regime.get("vol_ratio", 1.0) / 2.0, 0, 1)

        # Mean reversion features (23-26)
        mr = features.get("mean_reversion", {})
        vec[23] = np.clip(mr.get("halflife", 30) / 60, 0, 1)
        vec[24] = np.clip((mr.get("zscore", 0) + 3) / 6, 0, 1)
        vec[25] = 1.0 if mr.get("mean_reverting", False) else 0.0

        # Volume features (26-29)
        vol_f = features.get("volume", {})
        vec[26] = np.clip(vol_f.get("rel_volume", 1.0) / 3.0, 0, 1)
        vec[27] = np.clip((vol_f.get("volume_trend", 0) + 0.5) / 1.0, 0, 1)
        vec[28] = np.clip((vol_f.get("obv_slope", 0) + 1000) / 2000, 0, 1)

        # Composite (29-31)
        comp = features.get("composite_score", {})
        vec[29] = comp.get("score", 50) / 100
        vec[30] = comp.get("component_scores", {}).get("trend", 50) / 100
        vec[31] = comp.get("component_scores", {}).get("momentum", 50) / 100

        return vec

    def to_aether_factors(self, features: dict) -> dict:
        """
        Convert features into additional factors for Aether's SituationalAwareness.
        Returns scores on 0-100 scale compatible with the macro scoring engine.
        """
        comp = features.get("composite_score", {})
        vol = features.get("volatility", {})
        regime = features.get("regime", {})
        trend = features.get("trend", {})
        mr = features.get("mean_reversion", {})

        return {
            "quant_trend_score": comp.get("component_scores", {}).get("trend", 50),
            "quant_momentum_score": comp.get("component_scores", {}).get("momentum", 50),
            "quant_regime_score": comp.get("component_scores", {}).get("regime", 50),
            "quant_composite_score": comp.get("score", 50),
            "hurst_exponent": vol.get("hurst", 0.5),
            "garch_vol_forecast": vol.get("garch_forecast", 0.2),
            "regime_state": regime.get("state", "UNKNOWN"),
            "mean_reverting": mr.get("mean_reverting", False),
            "zscore": mr.get("zscore", 0),
        }

    def _default_features(self) -> dict:
        """Return neutral default features when data is insufficient."""
        return {
            "trend": {"direction": "UNKNOWN", "strength": 0, "kalman_slope": 0, "regression_slope": 0, "r_squared": 0, "ma_alignment": 0},
            "volatility": {"realized_vol": 0.2, "garch_forecast": 0.2, "hurst": 0.5, "vol_of_vol": 0, "regime": "STABLE"},
            "momentum": {"rsi": 50, "macd_histogram": 0, "macd_signal": "NEUTRAL", "bollinger_pct_b": 0.5, "roc_10": 0},
            "risk": {"var_95": 0.02, "cvar_95": 0.03, "tail_index": 3, "max_drawdown": 0.05},
            "regime": {"state": "UNKNOWN", "bull_prob": 0.33, "bear_prob": 0.33, "sideways_prob": 0.34, "vol_ratio": 1.0},
            "mean_reversion": {"halflife": 999, "zscore": 0, "ou_theta": 0, "mean_reverting": False},
            "volume": {"rel_volume": 1.0, "volume_trend": 0, "obv_slope": 0, "volume_spike": False},
            "composite_score": {"score": 50, "signal": "NEUTRAL", "component_scores": {"trend": 50, "momentum": 50, "regime": 50, "volatility": 50, "risk": 50}},
        }


# Global singleton
quant_features = QuantFeatureExtractor()
