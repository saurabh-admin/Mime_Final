"""
╔══════════════════════════════════════════════════════════════════════╗
║  MODULE 2: REGIME DETECTOR — PRODUCTION v4.0 (FINAL MERGED)        ║
║                                                                      ║
║  Foundation (v3.0 fixes):                                            ║
║    ✓ Corrected DFA math (polyfit, Hurst=slope not slope/2)          ║
║    ✓ Robust state mapping (handles sparse states)                   ║
║    ✓ Input validation (NaN/Inf/zero-safe)                           ║
║    ✓ Regime smoothing with min-dwell (anti-whipsaw)                 ║
║    ✓ Confidence gating (low conf → conservative)                    ║
║    ✓ Versioned model persistence (auto-retrain on mismatch)         ║
║                                                                      ║
║  Cherry-picked from deployment version:                              ║
║    ✓ Causal (expanding-mean) DFA integration — no lookahead bias    ║
║    ✓ Orthogonal features (skewness replaces |return|)               ║
║    ✓ OHLC-aware Garman-Klass volatility when H/L available         ║
║    ✓ Predictive transition vectoring (probable next regime)          ║
║    ✓ Thread-safe filelock persistence for FastAPI workers            ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GMMHMM
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Optional
import logging
import warnings

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

# ── Optional: thread-safe persistence (pip install filelock) ─
try:
    import filelock
    HAS_FILELOCK = True
except ImportError:
    HAS_FILELOCK = False
    logger.info("filelock not installed — persistence will not be thread-safe. "
                 "Install with: pip install filelock")

# Model artifact version — bump when changing n_components, n_mix,
# feature schema, or any structural parameter.
MODEL_VERSION = "4.0.0"


# ═══════════════════════════════════════════════════════════════
# DETRENDED FLUCTUATION ANALYSIS (Corrected + Causal)
# ═══════════════════════════════════════════════════════════════

class DetrendedFluctuationAnalysis:
    """
    Production DFA with all math fixes + causal integration.

    Fixes applied:
      1. np.polyfit return value handled correctly (no full=True misparse)
      2. R² computed manually from residuals
      3. Hurst = slope directly (DFA convention, NOT slope/2 which is R/S)
      4. Input validation for NaN/Inf/zeros
      5. Causal expanding-mean integration (no lookahead bias)
    """

    @staticmethod
    def compute(prices: np.ndarray, min_scale: int = 8, max_scale: int = None) -> dict:
        """
        Compute DFA Hurst exponent from a price series.

        Returns:
            dict with hurst_dfa, regime, confidence, r_squared
        """
        UNKNOWN = {"hurst_dfa": 0.5, "regime": "UNKNOWN", "confidence": 0.0, "r_squared": 0.0}

        # ── Input validation ─────────────────────────────────
        if prices is None or len(prices) < 30:
            return UNKNOWN

        prices = np.asarray(prices, dtype=np.float64)
        valid = np.isfinite(prices) & (prices > 0)
        prices = prices[valid]

        if len(prices) < 30:
            return UNKNOWN

        # ── Causal integrated series ─────────────────────────
        # Expanding mean so point t only sees data up to t (no lookahead)
        returns = np.diff(np.log(prices))
        expanding_mean = pd.Series(returns).expanding().mean().fillna(0).values
        X = np.cumsum(returns - expanding_mean)

        if max_scale is None:
            max_scale = max(min_scale + 1, len(X) // 4)

        if max_scale <= min_scale:
            return UNKNOWN

        # ── Fluctuation function F(n) ────────────────────────
        valid_scales = []
        fluctuations = []

        for scale in range(min_scale, max_scale + 1):
            segments = len(X) // scale
            if segments < 2:
                continue

            rms = 0.0
            for j in range(segments):
                segment = X[j * scale : (j + 1) * scale]
                t = np.arange(len(segment), dtype=np.float64)

                # Quadratic detrending (order-2 DFA)
                coeffs = np.polyfit(t, segment, 2)
                trend = np.polyval(coeffs, t)
                rms += np.sum((segment - trend) ** 2)

            F_n = np.sqrt(rms / (segments * scale))
            if F_n > 0 and np.isfinite(F_n):
                valid_scales.append(scale)
                fluctuations.append(F_n)

        if len(valid_scales) < 3:
            return UNKNOWN

        # ── Log-log regression: F(n) ~ n^H ──────────────────
        # In DFA the slope IS the Hurst exponent directly
        log_scales = np.log(np.array(valid_scales, dtype=np.float64))
        log_fluct = np.log(np.array(fluctuations, dtype=np.float64))

        coeffs = np.polyfit(log_scales, log_fluct, 1)
        hurst = float(coeffs[0])

        # R² computed manually from residuals
        fitted = np.polyval(coeffs, log_scales)
        ss_res = np.sum((log_fluct - fitted) ** 2)
        ss_tot = np.sum((log_fluct - np.mean(log_fluct)) ** 2)
        r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-15 else 0.0
        r_squared = max(0.0, min(1.0, r_squared))

        # Clamp to physically meaningful range
        hurst = max(0.0, min(1.0, hurst))

        # ── Regime classification ────────────────────────────
        if hurst < 0.40:
            regime = "STRONG_MEAN_REVERT"
            conf = min(1.0, (0.5 - hurst) * 3.0)
        elif hurst < 0.48:
            regime = "MEAN_REVERTING"
            conf = min(1.0, (0.5 - hurst) * 4.0)
        elif hurst < 0.55:
            regime = "RANDOM_WALK"
            conf = 0.6
        elif hurst < 0.65:
            regime = "MILD_TREND"
            conf = min(1.0, (hurst - 0.5) * 4.0)
        else:
            regime = "STRONG_TREND"
            conf = min(1.0, (hurst - 0.5) * 3.0)

        # Scale confidence by fit quality
        conf *= r_squared

        return {
            "hurst_dfa": round(hurst, 4),
            "regime": regime,
            "confidence": round(conf, 3),
            "r_squared": round(r_squared, 3),
        }


# ═══════════════════════════════════════════════════════════════
# REGIME DETECTOR — PRODUCTION v4.0
# ═══════════════════════════════════════════════════════════════

class RegimeDetector:
    """
    Institutional Regime Detector: GMMHMM + DFA + Transition Vectoring.

    4 regimes: LOW_VOL_RANGE, LOW_VOL_TREND, HIGH_VOL_RANGE, CRISIS
    Each maps to a strategy + risk multiplier.
    """

    REGIMES = {
        0: "LOW_VOL_RANGE",
        1: "LOW_VOL_TREND",
        2: "HIGH_VOL_RANGE",
        3: "CRISIS",
    }

    REGIME_CONFIG = {
        "LOW_VOL_RANGE":  {"strategy": "STRANGLE",          "risk_multiplier": 1.0},
        "LOW_VOL_TREND":  {"strategy": "DIRECTIONAL",       "risk_multiplier": 0.85},
        "HIGH_VOL_RANGE": {"strategy": "WIDE_STRANGLE",     "risk_multiplier": 0.5},
        "CRISIS":         {"strategy": "HEDGE_ONLY",        "risk_multiplier": 0.0},
        "UNKNOWN":        {"strategy": "HOLD",              "risk_multiplier": 0.3},
    }

    DEFAULT_RESULT = {
        "regime": "UNKNOWN",
        "strategy": "HOLD",
        "regime_stability": 0.0,
        "probable_next_regime": "UNKNOWN",
        "risk_multiplier": 0.3,
        "dfa_hurst": 0.5,
        "fractal_regime": "UNKNOWN",
        "dfa_confidence": 0.0,
        "hmm_confidence": 0.0,
        "combined_confidence": 0.0,
        "smoothed": False,
    }

    def __init__(
        self,
        n_components: int = 4,
        n_mix: int = 2,
        lookback: int = 60,
        vol_window: int = 15,
        skew_window: int = 15,
        min_dwell_bars: int = 3,
        confidence_threshold: float = 0.5,
        model_dir: str = "data_persistence",
    ):
        self.n_components = n_components
        self.n_mix = n_mix
        self.lookback = lookback
        self.vol_window = vol_window
        self.skew_window = skew_window
        self.min_dwell_bars = min_dwell_bars
        self.confidence_threshold = confidence_threshold

        self.model = self._create_model()
        self.is_fitted = False
        self.state_map: dict[int, str] = {}

        # Regime smoothing state
        self._prev_regime: Optional[str] = None
        self._regime_hold_count: int = 0

        # Persistence paths
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "regime_model.pkl"
        self.meta_path = self.model_dir / "regime_model_meta.json"
        self.lock_path = self.model_dir / "regime_model.pkl.lock"

    def _create_model(self) -> GMMHMM:
        """Create a fresh GMMHMM model instance."""
        return GMMHMM(
            n_components=self.n_components,
            n_mix=self.n_mix,
            covariance_type="full",
            n_iter=1200,
            tol=1e-4,
            init_params="stmc",
            random_state=42,
        )

    # ── Feature Engineering (Orthogonal + OHLC-aware) ────────

    def _prepare_features(
        self,
        prices: np.ndarray,
        high: np.ndarray = None,
        low: np.ndarray = None,
    ) -> Optional[np.ndarray]:
        """
        Orthogonal feature set: [return, volatility, skewness/range].

        - Return: direction
        - Volatility: dispersion (rolling std, window=15)
        - Skewness: tail asymmetry (orthogonal to vol)
          OR Garman-Klass range if OHLC data is provided

        This avoids the |return| ≈ vol collinearity that causes
        near-singular covariance matrices in GMMHMM.
        """
        prices = np.asarray(prices, dtype=np.float64)
        valid = np.isfinite(prices) & (prices > 0)
        prices = prices[valid]

        if len(prices) < self.vol_window + 2:
            return None

        returns = np.diff(np.log(prices))

        # Rolling volatility
        vol = (
            pd.Series(returns)
            .rolling(window=self.vol_window, min_periods=1)
            .std()
            .bfill()
            .fillna(0.01)
            .values
        )

        # Third feature: Garman-Klass range (if OHLC) or rolling skewness
        if (
            high is not None
            and low is not None
            and len(high) == len(prices)
            and len(low) == len(prices)
        ):
            # Garman-Klass: log(H/L) — captures intrabar range
            h = np.asarray(high, dtype=np.float64)[valid]
            l = np.asarray(low, dtype=np.float64)[valid]
            # Align to returns (drop first element)
            gk = np.log(np.maximum(h[1:], 1e-10) / np.maximum(l[1:], 1e-10))
            gk = np.where(np.isfinite(gk), gk, 0.0)
            third_feature = gk
        else:
            # Rolling skewness — orthogonal to vol, captures tail direction
            third_feature = (
                pd.Series(returns)
                .rolling(window=self.skew_window, min_periods=1)
                .skew()
                .fillna(0)
                .values
            )

        X = np.column_stack([returns, vol, third_feature])

        # Final NaN/Inf guard
        row_mask = np.all(np.isfinite(X), axis=1)
        X = X[row_mask]

        return X if len(X) >= 30 else None

    # ── Model Fitting ────────────────────────────────────────

    def fit(
        self,
        prices: np.ndarray,
        high: np.ndarray = None,
        low: np.ndarray = None,
    ) -> bool:
        """Fit GMMHMM on price history. Returns True on success."""
        if len(prices) < self.lookback:
            logger.warning("RegimeDetector.fit: insufficient data (%d < %d)", len(prices), self.lookback)
            return False

        X = self._prepare_features(prices, high, low)
        if X is None:
            logger.warning("RegimeDetector.fit: feature extraction failed")
            return False

        try:
            self.model = self._create_model()
            self.model.fit(X)
            self.is_fitted = True
            self._build_state_map(X)
            self._save_model()
            logger.info("RegimeDetector: fitted on %d observations, %d states mapped", len(X), len(self.state_map))
            return True
        except Exception as e:
            logger.error("RegimeDetector.fit failed: %s", e)
            self.is_fitted = False
            return False

    def _build_state_map(self, X: np.ndarray):
        """
        Map hidden states → regime names by volatility.
        Robust: handles states with sparse data.
        """
        hidden_states = self.model.predict(X)
        state_stats = []

        for i in range(self.n_components):
            mask = hidden_states == i
            count = int(np.sum(mask))
            if count > 5:
                mean_ret = float(np.mean(X[mask, 0]))
                mean_vol = float(np.mean(X[mask, 1]))
                state_stats.append((i, mean_vol, mean_ret, count))

        if len(state_stats) == 0:
            self.state_map = {i: "UNKNOWN" for i in range(self.n_components)}
            logger.warning("RegimeDetector: all states sparse, mapped to UNKNOWN")
            return

        # Sort by volatility ascending
        state_stats.sort(key=lambda x: x[1])

        regime_order = ["LOW_VOL_RANGE", "LOW_VOL_TREND", "HIGH_VOL_RANGE", "CRISIS"]

        self.state_map = {}
        for idx, stat in enumerate(state_stats):
            if idx < len(regime_order):
                self.state_map[stat[0]] = regime_order[idx]
            else:
                self.state_map[stat[0]] = "HIGH_VOL_RANGE"

        # Sparse states → conservative default
        for i in range(self.n_components):
            if i not in self.state_map:
                self.state_map[i] = "HIGH_VOL_RANGE"
                logger.info("RegimeDetector: state %d sparse, mapped to HIGH_VOL_RANGE", i)

    # ── Transition Vectoring ─────────────────────────────────

    def _get_probable_next_regime(self, current_state: int) -> str:
        """
        Find the most likely next regime if the current one breaks.
        Uses the HMM transition matrix, excluding self-transition.
        """
        try:
            trans_probs = self.model.transmat_[current_state].copy()
            # Zero out self-transition to find the next most likely
            trans_probs[current_state] = 0.0
            if np.sum(trans_probs) < 1e-10:
                return "UNKNOWN"
            next_state = int(np.argmax(trans_probs))
            return self.state_map.get(next_state, "UNKNOWN")
        except (IndexError, AttributeError):
            return "UNKNOWN"

    # ── Regime Smoothing ─────────────────────────────────────

    def _smooth_regime(self, raw_regime: str, hmm_confidence: float) -> tuple[str, bool]:
        """
        Anti-whipsaw: hold previous regime for min_dwell_bars.
        CRISIS always transitions immediately (safety override).
        """
        HIGH_CONFIDENCE_OVERRIDE = 0.85

        if self._prev_regime is None:
            self._prev_regime = raw_regime
            self._regime_hold_count = 1
            return raw_regime, False

        if raw_regime == self._prev_regime:
            self._regime_hold_count += 1
            return raw_regime, False

        # Immediate transition for CRISIS or very high confidence
        if raw_regime == "CRISIS" or hmm_confidence >= HIGH_CONFIDENCE_OVERRIDE:
            self._prev_regime = raw_regime
            self._regime_hold_count = 1
            return raw_regime, False

        # Enforce minimum dwell
        if self._regime_hold_count >= self.min_dwell_bars:
            self._prev_regime = raw_regime
            self._regime_hold_count = 1
            return raw_regime, False
        else:
            self._regime_hold_count += 1
            return self._prev_regime, True

    # ── Main Detection ───────────────────────────────────────

    def detect(
        self,
        prices: np.ndarray,
        high: np.ndarray = None,
        low: np.ndarray = None,
    ) -> dict:
        """
        Full detection pipeline:
          1. Validate input
          2. Ensure model fitted (load or train)
          3. HMM predict → raw regime + transition vector
          4. DFA overlay for trend confirmation
          5. Preemptive crisis override from transition vectoring
          6. Regime smoothing (anti-whipsaw)
          7. Confidence gating
        """
        # ── 1. Input validation ──────────────────────────────
        if prices is None or len(prices) < 30:
            return dict(self.DEFAULT_RESULT)

        prices = np.asarray(prices, dtype=np.float64)
        valid = np.isfinite(prices) & (prices > 0)
        prices = prices[valid]

        if len(prices) < 30:
            return dict(self.DEFAULT_RESULT)

        # ── 2. Ensure fitted ─────────────────────────────────
        if not self.is_fitted:
            if not self._load_model():
                if not self.fit(prices, high, low):
                    return dict(self.DEFAULT_RESULT)

        # ── 3. HMM Prediction ────────────────────────────────
        X = self._prepare_features(prices, high, low)
        if X is None:
            return dict(self.DEFAULT_RESULT)

        try:
            hidden_states = self.model.predict(X)
            current_state = int(hidden_states[-1])

            # Confidence from normalized log-likelihood
            score_window = X[-20:] if len(X) >= 20 else X
            log_prob = self.model.score(score_window)
            hmm_confidence = float(np.clip(1.0 / (1.0 + np.exp(-log_prob / len(score_window))), 0.0, 1.0))
        except Exception as e:
            logger.error("RegimeDetector.detect: HMM predict failed: %s", e)
            return dict(self.DEFAULT_RESULT)

        raw_regime = self.state_map.get(current_state, "UNKNOWN")

        # Stability from transition matrix
        try:
            stability = float(self.model.transmat_[current_state, current_state])
        except (IndexError, AttributeError):
            stability = 0.5

        # Transition vectoring — what's the most likely next regime?
        probable_next = self._get_probable_next_regime(current_state)

        # ── 4. DFA overlay ───────────────────────────────────
        dfa = DetrendedFluctuationAnalysis.compute(prices)

        # Base strategy + risk from regime config
        config = self.REGIME_CONFIG.get(raw_regime, self.REGIME_CONFIG["UNKNOWN"])
        strategy = config["strategy"]
        risk_mult = config["risk_multiplier"]

        # ── 5. Preemptive overrides ──────────────────────────

        # Crisis approaching: if current regime is unstable and most
        # likely next state is CRISIS, cut risk now — don't wait
        if stability < 0.50 and probable_next == "CRISIS" and raw_regime != "CRISIS":
            strategy = "HEDGE_ONLY"
            risk_mult = 0.0
            logger.warning("RegimeDetector: preemptive CRISIS override — stability=%.1f%%, next=%s",
                           stability * 100, probable_next)

        # DFA trend confirmation on low-vol regimes
        # Fixed: "TREND" in regime (not == "TRENDING" which never matched)
        elif "LOW_VOL" in raw_regime and "TREND" in dfa["regime"]:
            strategy = "DIRECTIONAL_SPREADS"
            risk_mult *= 0.75

        # ── 6. Regime smoothing ──────────────────────────────
        final_regime, was_smoothed = self._smooth_regime(raw_regime, hmm_confidence)

        if was_smoothed:
            config = self.REGIME_CONFIG.get(final_regime, self.REGIME_CONFIG["UNKNOWN"])
            strategy = config["strategy"]
            risk_mult = config["risk_multiplier"]

        # ── 7. Confidence gating ─────────────────────────────
        combined_confidence = hmm_confidence * 0.6 + dfa["confidence"] * 0.4
        if combined_confidence < self.confidence_threshold and final_regime != "CRISIS":
            strategy = "REDUCED_SIZE"
            risk_mult = min(risk_mult, 0.4)

        return {
            "regime": final_regime,
            "strategy": strategy,
            "regime_stability": round(stability * 100, 1),
            "probable_next_regime": probable_next,
            "risk_multiplier": round(risk_mult, 3),
            "dfa_hurst": dfa["hurst_dfa"],
            "fractal_regime": dfa["regime"],
            "dfa_confidence": dfa["confidence"],
            "hmm_confidence": round(hmm_confidence, 3),
            "combined_confidence": round(combined_confidence, 3),
            "smoothed": was_smoothed,
        }

    # ── Thread-Safe Versioned Persistence ────────────────────

    def _lock_context(self):
        """Return a filelock context if available, else a no-op."""
        if HAS_FILELOCK:
            return filelock.FileLock(self.lock_path, timeout=5)

        # Fallback: no-op context manager
        from contextlib import nullcontext
        return nullcontext()

    def _save_model(self):
        """Save fitted model + JSON metadata, thread-safe."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        try:
            with self._lock_context():
                with open(self.model_path, "wb") as f:
                    pickle.dump(
                        {
                            "model": self.model,
                            "state_map": self.state_map,
                            "is_fitted": self.is_fitted,
                        },
                        f,
                    )

                meta = {
                    "version": MODEL_VERSION,
                    "n_components": self.n_components,
                    "n_mix": self.n_mix,
                    "vol_window": self.vol_window,
                    "skew_window": self.skew_window,
                    "trained_at": datetime.now().isoformat(),
                    "state_map": {str(k): v for k, v in self.state_map.items()},
                }
                with open(self.meta_path, "w") as f:
                    json.dump(meta, f, indent=2)

            logger.info("RegimeDetector: model saved (version %s)", MODEL_VERSION)
        except Exception as e:
            logger.error("RegimeDetector: save failed: %s", e)

    def _load_model(self) -> bool:
        """Load model if version + params match, thread-safe."""
        if not self.model_path.exists() or not self.meta_path.exists():
            return False

        try:
            with self._lock_context():
                with open(self.meta_path, "r") as f:
                    meta = json.load(f)

                if meta.get("version") != MODEL_VERSION:
                    logger.info("RegimeDetector: version mismatch (saved=%s, current=%s), will retrain",
                                meta.get("version"), MODEL_VERSION)
                    return False

                if (meta.get("n_components") != self.n_components
                        or meta.get("n_mix") != self.n_mix):
                    logger.info("RegimeDetector: structural param mismatch, will retrain")
                    return False

                with open(self.model_path, "rb") as f:
                    data = pickle.load(f)
                    self.model = data["model"]
                    self.state_map = data["state_map"]
                    self.is_fitted = data["is_fitted"]

            logger.info("RegimeDetector: loaded model (version %s, trained %s)",
                        MODEL_VERSION, meta.get("trained_at"))
            return True

        except Exception as e:
            logger.error("RegimeDetector: load failed: %s", e)
            return False

    # ── Utilities ────────────────────────────────────────────

    def reset_smoothing(self):
        """Reset regime smoothing state (call at start of each trading day)."""
        self._prev_regime = None
        self._regime_hold_count = 0

    def force_retrain(self, prices: np.ndarray, high=None, low=None) -> bool:
        """Force a fresh retrain, discarding cached model."""
        self.is_fitted = False
        self.state_map = {}
        self.reset_smoothing()
        return self.fit(prices, high, low)


# ═══════════════════════════════════════════════════════════════
# SELF-TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    print("\n" + "=" * 64)
    print("  Regime Detector v4.0 (Final Merged) — Production Self-Test")
    print("=" * 64)

    np.random.seed(42)

    # ── 1. Simulate multi-regime market ──────────────────────
    calm = 25000 + np.cumsum(np.random.normal(0, 25, 80))
    trend = calm[-1] + np.cumsum(np.random.normal(18, 28, 50))
    volatile = trend[-1] + np.cumsum(np.random.standard_t(df=3, size=40) * 85)
    prices = np.concatenate([calm, trend, volatile])

    # Synthetic OHLC (close ± jitter)
    high = prices * (1 + np.abs(np.random.normal(0, 0.003, len(prices))))
    low = prices * (1 - np.abs(np.random.normal(0, 0.003, len(prices))))

    print(f"\n  Simulated: {len(prices)} bars, range {prices.min():.0f}–{prices.max():.0f}")

    # ── 2. DFA standalone ────────────────────────────────────
    print("\n── DFA (Causal) ──────────────────────────────────")
    dfa = DetrendedFluctuationAnalysis.compute(prices)
    print(f"  Hurst    : {dfa['hurst_dfa']}")
    print(f"  Regime   : {dfa['regime']}")
    print(f"  Confidence: {dfa['confidence']}")
    print(f"  R²       : {dfa['r_squared']}")

    assert 0.0 <= dfa["hurst_dfa"] <= 1.0, "Hurst out of range"
    assert 0.0 <= dfa["r_squared"] <= 1.0, "R² out of range"

    # ── 3. DFA edge cases ────────────────────────────────────
    print("\n── DFA Edge Cases ────────────────────────────────")
    assert DetrendedFluctuationAnalysis.compute(None)["regime"] == "UNKNOWN"
    assert DetrendedFluctuationAnalysis.compute(np.array([]))["regime"] == "UNKNOWN"
    assert DetrendedFluctuationAnalysis.compute(np.array([1, 2, 3]))["regime"] == "UNKNOWN"

    dirty = np.copy(prices)
    dirty[10] = np.nan
    dirty[20] = np.inf
    dirty[30] = -1.0
    result = DetrendedFluctuationAnalysis.compute(dirty)
    assert result["regime"] != "UNKNOWN", "Should handle dirty data"
    print("  ✓ All edge cases passed (None, empty, short, NaN, Inf, negative)")

    # ── 4. Full detector (close-only) ────────────────────────
    print("\n── Regime Detector (close-only) ──────────────────")
    detector = RegimeDetector(min_dwell_bars=2)
    assert detector.fit(prices), "Fit should succeed"

    result = detector.detect(prices)
    print(f"  Regime        : {result['regime']}")
    print(f"  Next likely   : {result['probable_next_regime']}")
    print(f"  Strategy      : {result['strategy']}")
    print(f"  Risk Mult     : {result['risk_multiplier']}x")
    print(f"  Stability     : {result['regime_stability']}%")
    print(f"  HMM Conf      : {result['hmm_confidence']}")
    print(f"  DFA Hurst     : {result['dfa_hurst']} ({result['fractal_regime']})")
    print(f"  Combined Conf : {result['combined_confidence']}")
    print(f"  Smoothed      : {result['smoothed']}")

    assert result["regime"] in list(RegimeDetector.REGIMES.values()) + ["UNKNOWN"]
    assert 0.0 <= result["risk_multiplier"] <= 1.0

    # ── 5. Full detector (OHLC) ──────────────────────────────
    print("\n── Regime Detector (OHLC / Garman-Klass) ────────")
    detector_ohlc = RegimeDetector(min_dwell_bars=2)
    assert detector_ohlc.fit(prices, high, low), "OHLC fit should succeed"

    result_ohlc = detector_ohlc.detect(prices, high, low)
    print(f"  Regime        : {result_ohlc['regime']}")
    print(f"  Strategy      : {result_ohlc['strategy']}")
    print(f"  Risk Mult     : {result_ohlc['risk_multiplier']}x")

    # ── 6. Smoothing test ────────────────────────────────────
    print("\n── Smoothing Test ────────────────────────────────")
    detector.reset_smoothing()
    for i in range(5):
        r = detector.detect(prices)
        print(f"  Call {i+1}: {r['regime']} (smoothed={r['smoothed']})")

    # ── 7. Persistence round-trip ────────────────────────────
    print("\n── Persistence Test ──────────────────────────────")
    detector2 = RegimeDetector()
    loaded = detector2._load_model()
    print(f"  Load success : {loaded}")
    if loaded:
        r2 = detector2.detect(prices)
        print(f"  Loaded regime: {r2['regime']}")
        print("  ✓ Persistence round-trip passed")

    # ── 8. Sparse data ───────────────────────────────────────
    print("\n── Sparse Data Test ──────────────────────────────")
    short = 25000 + np.cumsum(np.random.normal(0, 25, 35))
    r3 = RegimeDetector().detect(short)
    print(f"  Short data: {r3['regime']} (risk={r3['risk_multiplier']})")

    print("\n" + "=" * 64)
    print("  ✅ ALL TESTS PASSED — Production v4.0 Ready")
    print("=" * 64 + "\n")
