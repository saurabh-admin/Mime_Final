"""
╔══════════════════════════════════════════════════════════════════════╗
║  AutoTrainer Signal Bridge v1.0                                      ║
║  Connects AutoTrainer's PPO+FiLM model to daily_signals_v3.py        ║
║                                                                      ║
║  THE PROBLEM:                                                        ║
║    AutoTrainer trains models/autotrainer/best_model.pt               ║
║    daily_signals_v3.py loads core_nexus_model.pt (old A2C)           ║
║    → AutoTrainer's learnings are NEVER USED for live signals         ║
║                                                                      ║
║  THIS FILE BRIDGES THAT GAP:                                         ║
║    1. Loads AutoTrainer's best_model.pt (PPO + FiLM + regime)        ║
║    2. Wraps it in the SAME interface as CoreNexusV3                   ║
║    3. daily_signals_v3.py can use it as a drop-in replacement         ║
║                                                                      ║
║  Usage in daily_signals_v3.py:                                       ║
║    from autotrainer_bridge import AutoTrainerSignalEngine             ║
║    engine = AutoTrainerSignalEngine()  # loads best_model.pt         ║
║    signal = engine.generate_signal(prices, volumes, "RELIANCE.NS")   ║
║                                                                      ║
║  Usage as ensemble member:                                           ║
║    # AutoTrainer is one vote alongside CoreNexus + Ensemble          ║
║    at_signal = at_engine.generate_signal(prices, volumes, sym)       ║
║    cn_signal = core_nexus.generate_signal(prices, volumes, sym)      ║
║    final = combine_signals(at_signal, cn_signal)                     ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import torch
import logging
from datetime import datetime
from pathlib import Path

log = logging.getLogger('AutoTrainerBridge')

# ── Constants (same as autotrainer.py) ──
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ACTION_MAP = {0: "BUY", 1: "SELL", 2: "HOLD"}
MIN_SIGNAL_CONFIDENCE = 0.60

REGIME_MAP = {
    'CRISIS': 0, 'HIGH_VOL_RANGE': 1, 'HIGH_VOL_TREND': 2,
    'LOW_VOL_TREND': 3, 'LOW_VOL_RANGE': 4, 'UNKNOWN': 5,
    'MEAN_REVERSION': 5,
}


class AutoTrainerSignalEngine:
    """
    Drop-in replacement for CoreNexusV3 that uses AutoTrainer's
    PPO + FiLM model instead of the old A2C agent.

    Same interface:
        signal = engine.generate_signal(prices, volumes, symbol)

    Returns the same dict format as CoreNexusV3, so daily_signals_v3.py
    doesn't need to change its downstream processing.

    What's different under the hood:
        Old (CoreNexusV3):
            32 features → A2C(128) → action + value
            No regime awareness. No transaction costs in training.
            Trained on ~64 samples then discards.

        New (AutoTrainer):
            32 features → FiLM(regime) → PPO(256×2) → action + value
            Regime-conditioned: CRISIS amplifies risk features,
            BULL amplifies momentum features. Trained with PER on
            53 symbols with IS-weighted loss and transaction costs.
    """

    def __init__(self, model_dir='models/autotrainer', model_tag='best'):
        """
        Load the AutoTrainer model.

        Args:
            model_dir: Directory containing best_model.pt / latest_model.pt
            model_tag: 'best' or 'latest'
        """
        self.model = None
        self.model_loaded = False
        self.model_step = 0
        self.model_sharpe = 0.0
        self.model_date = 'unknown'

        # Feature extractor (same as CoreNexusV3 — same 32 features)
        try:
            from quant_integration import QuantFeatureExtractor
            self.feature_extractor = QuantFeatureExtractor()
            self.has_quant = True
        except ImportError:
            self.has_quant = False
            log.warning("QuantFeatureExtractor not available — using basic features")

        # Regime detector
        try:
            from regime_detector import RegimeDetector
            self.regime_detector = RegimeDetector(n_components=3)
            self.has_regime = True
        except ImportError:
            self.has_regime = False

        # Load the trained model
        self._load_model(model_dir, model_tag)

    def _load_model(self, model_dir, model_tag):
        """Load AutoTrainer checkpoint."""
        path = Path(model_dir) / f'{model_tag}_model.pt'
        if not path.exists():
            # Try alternate tag
            alt = 'latest' if model_tag == 'best' else 'best'
            path = Path(model_dir) / f'{alt}_model.pt'

        if not path.exists():
            log.warning(f"No AutoTrainer model found in {model_dir}/")
            return

        try:
            from autotrainer import ImprovedActorCritic
            ckpt = torch.load(path, map_location=DEVICE, weights_only=False)

            # Create model with same architecture as training
            # Config params are nested under 'config' key in checkpoint
            cfg = ckpt.get('config', {})
            state_dim = cfg.get('state_dim', 32)
            hidden_dim = cfg.get('hidden_dim', 256)
            action_dim = 3   # always BUY/SELL/HOLD
            n_regimes = 6    # always 6 regimes

            self.model = ImprovedActorCritic(
                state_dim=state_dim,
                hidden_dim=hidden_dim,
                action_dim=action_dim,
                n_regimes=n_regimes,
            ).to(DEVICE)

            self.model.load_state_dict(ckpt['model_state'])
            self.model.eval()

            self.model_step = ckpt.get('train_step', 0)
            self.model_sharpe = ckpt.get('best_val_sharpe', 0.0)
            self.model_date = ckpt.get('timestamp', 'unknown')[:10]
            self.model_loaded = True

            log.info(f"AutoTrainer model loaded: step={self.model_step} "
                     f"sharpe={self.model_sharpe:.2f} date={self.model_date}")

        except Exception as e:
            log.error(f"Failed to load AutoTrainer model: {e}")
            self.model_loaded = False

    def _extract_features(self, prices, volumes=None):
        """Extract 32-dim feature vector (same as CoreNexusV3)."""
        if self.has_quant and len(prices) >= 50:
            features = self.feature_extractor.extract_all(prices, volumes)
            fv = self.feature_extractor.to_feature_vector(features)
            fv = np.nan_to_num(fv, nan=0.0, posinf=1.0, neginf=0.0)
            fv = np.clip(fv, -10.0, 10.0).astype(np.float32)
            return fv, features
        else:
            # Basic fallback features
            fv = np.zeros(32, dtype=np.float32)
            if len(prices) >= 20:
                rets = np.diff(np.log(np.maximum(prices[-21:], 1e-8)))
                fv[0] = np.mean(rets[-5:]) * 100       # Short trend
                fv[1] = np.mean(rets) * 100             # Medium trend
                fv[5] = np.std(rets) * np.sqrt(252)     # Realized vol
                fv[10] = self._rsi(prices)              # RSI
                fv = np.nan_to_num(fv, nan=0.0)
            return fv, {}

    def _detect_regime(self, prices):
        """Detect market regime → integer ID for FiLM."""
        if self.has_regime and len(prices) >= 60:
            try:
                result = self.regime_detector.detect(prices)
                regime_str = result.get('regime', 'UNKNOWN')
                return REGIME_MAP.get(regime_str, 5)
            except Exception:
                pass
        # Fallback: simple vol-based regime
        if len(prices) >= 30:
            rets = np.diff(np.log(np.maximum(prices[-31:], 1e-8)))
            vol = np.std(rets) * np.sqrt(252)
            if vol > 0.40:
                return 0  # CRISIS
            elif vol > 0.25:
                return 1  # HIGH_VOL_RANGE
            else:
                return 3  # LOW_VOL_TREND
        return 5  # UNKNOWN

    @staticmethod
    def _rsi(prices, period=14):
        """Basic RSI calculation."""
        if len(prices) < period + 1:
            return 50.0
        delta = np.diff(prices[-(period+1):])
        gain = np.mean(delta[delta > 0]) if np.any(delta > 0) else 0
        loss = -np.mean(delta[delta < 0]) if np.any(delta < 0) else 0
        if loss == 0:
            return 100.0
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def generate_signal(self, prices: np.ndarray, volumes=None,
                        symbol: str = "") -> dict:
        """
        Generate trading signal — SAME INTERFACE as CoreNexusV3.

        This is the bridge. daily_signals_v3.py calls this exactly
        the same way it calls core_nexus.generate_signal().

        What happens:
            1. Extract 32 features (QuantFeatureExtractor — same as before)
            2. Detect regime (HMM — same as before)
            3. FiLM conditions features on regime (NEW — this is the upgrade)
            4. PPO policy outputs action probabilities (NEW — replaces old A2C)
            5. Return signal in CoreNexusV3 format

        The key difference is step 3: FiLM learns gamma/beta per regime.
        In CRISIS, it amplifies risk features and suppresses momentum.
        In LOW_VOL_TREND, it amplifies momentum and suppresses risk.
        The old A2C saw the same features regardless of market state.
        """
        if not self.model_loaded:
            return {
                "symbol": symbol, "action": "HOLD", "confidence": 0,
                "score": 50, "reason": "AutoTrainer model not loaded",
                "engine": "autotrainer", "type": "Neural+Quant+Regime",
            }

        if len(prices) < 50:
            return {
                "symbol": symbol, "action": "HOLD", "confidence": 0,
                "score": 50, "reason": "Insufficient data (<50 bars)",
                "engine": "autotrainer", "type": "Neural+Quant+Regime",
            }

        # Step 1: Same 32 features as CoreNexusV3
        fv, features = self._extract_features(prices, volumes)

        # Step 2: Detect regime
        regime_id = self._detect_regime(prices)

        # Step 3-4: FiLM + PPO (THE NEW PART)
        action, log_prob, value, entropy = self.model.get_action(fv, regime_id)

        # Convert log_prob to confidence
        confidence = float(np.exp(log_prob))  # P(chosen action)
        action_str = ACTION_MAP[action] if confidence >= MIN_SIGNAL_CONFIDENCE else "HOLD"

        # Composite score from features
        comp_score = features.get("composite_score", {}).get("score", 50) if features else 50
        daily_chg = (prices[-1] / prices[-2] - 1) * 100 if len(prices) > 1 else 0

        severity = "HIGH" if confidence > 0.75 and abs(comp_score - 50) > 15 else (
            "MEDIUM" if confidence > 0.60 else "LOW")

        regime_names = {0: 'CRISIS', 1: 'HIGH_VOL_RANGE', 2: 'HIGH_VOL_TREND',
                        3: 'LOW_VOL_TREND', 4: 'LOW_VOL_RANGE', 5: 'UNKNOWN'}

        return {
            "symbol": symbol,
            "action": action_str,
            "confidence": round(confidence, 4),
            "value_estimate": round(float(value), 4),
            "severity": severity,
            "score": round(comp_score, 1),
            "close": round(float(prices[-1]), 2),
            "daily_change": round(daily_chg, 2),
            "quant_features": {
                "trend": features.get("trend", {}).get("direction", "unknown") if features else "unknown",
                "hurst": features.get("volatility", {}).get("hurst", 0) if features else 0,
                "rsi": features.get("momentum", {}).get("rsi", 50) if features else 50,
                "regime": regime_names.get(regime_id, "UNKNOWN"),
                "garch_vol": features.get("volatility", {}).get("garch_forecast", 0) if features else 0,
                "zscore": features.get("mean_reversion", {}).get("zscore", 0) if features else 0,
            },
            "feature_vector_nonzero": int(np.count_nonzero(fv)),
            # ── NEW: AutoTrainer metadata ──
            "engine": "autotrainer",
            "type": "Neural+Quant+Regime(FiLM)",
            "model_step": self.model_step,
            "model_sharpe": self.model_sharpe,
            "regime_id": regime_id,
            "regime_name": regime_names.get(regime_id, "UNKNOWN"),
            "entropy": round(float(entropy), 4),
            "timestamp": datetime.now().isoformat(),
        }

    def generate_signals_batch(self, data_dict: dict) -> list:
        """Batch signal generation — same interface as CoreNexusV3."""
        signals = []
        for symbol, df in data_dict.items():
            try:
                p = df["Close"].values.flatten().astype(float)
                v = df["Volume"].values.flatten() if "Volume" in df.columns else None
                signals.append(self.generate_signal(p, v, symbol))
            except Exception as e:
                signals.append({"symbol": symbol, "action": "HOLD", "reason": str(e)})
        signals.sort(key=lambda x: x.get("score", 0), reverse=True)
        return signals


# ═══════════════════════════════════════════════════════════════
#  ENSEMBLE COMBINER — AutoTrainer + CoreNexus + Aether
# ═══════════════════════════════════════════════════════════════

def combine_signals(at_signal: dict, cn_signal: dict,
                    at_weight: float = 0.6, cn_weight: float = 0.4) -> dict:
    """
    Combine AutoTrainer and CoreNexus signals.

    Why 60/40 toward AutoTrainer:
      - PPO is more stable than A2C (clipped surrogate prevents catastrophic updates)
      - FiLM regime conditioning gives it an information advantage
      - Trained on 53 symbols with transaction costs (more realistic)
      - PER with IS weights means the training wasn't biased

    When to trust CoreNexus more:
      - AutoTrainer model is old (>7 days since training)
      - AutoTrainer model has low step count (<50 steps)
      - Symbol not in AutoTrainer's training universe

    Returns signal in same format, with 'engine': 'ensemble'.
    """
    at_action = at_signal.get('action', 'HOLD')
    cn_action = cn_signal.get('action', 'HOLD')
    at_conf = at_signal.get('confidence', 0)
    cn_conf = cn_signal.get('confidence', 0)

    # Agreement bonus: both models agree → higher confidence
    if at_action == cn_action and at_action != 'HOLD':
        combined_conf = min(at_conf * at_weight + cn_conf * cn_weight + 0.10, 0.99)
        action = at_action
    elif at_action == 'HOLD' and cn_action == 'HOLD':
        combined_conf = 0
        action = 'HOLD'
    elif at_action != 'HOLD' and cn_action == 'HOLD':
        # Only AT has a signal — use it but slightly reduce confidence
        combined_conf = at_conf * at_weight * 0.9
        action = at_action if combined_conf >= MIN_SIGNAL_CONFIDENCE else 'HOLD'
    elif cn_action != 'HOLD' and at_action == 'HOLD':
        combined_conf = cn_conf * cn_weight * 0.9
        action = cn_action if combined_conf >= MIN_SIGNAL_CONFIDENCE else 'HOLD'
    else:
        # Disagreement: BUY vs SELL → HOLD (conflicting signals)
        action = 'HOLD'
        combined_conf = 0

    # Use AT's score/value as base (more sophisticated model)
    return {
        **at_signal,
        "action": action,
        "confidence": round(combined_conf, 4),
        "engine": "ensemble(AT+CN)",
        "at_action": at_action, "at_confidence": at_conf,
        "cn_action": cn_action, "cn_confidence": cn_conf,
        "agreement": at_action == cn_action,
    }


# ═══════════════════════════════════════════════════════════════
#  QUICK TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')

    print("\n  AutoTrainer Signal Bridge v1.0")
    print("  " + "=" * 50)

    engine = AutoTrainerSignalEngine()

    if engine.model_loaded:
        print(f"  Model: step={engine.model_step} sharpe={engine.model_sharpe:.2f}")

        # Quick test with synthetic data
        prices = np.random.lognormal(mean=0.0003, sigma=0.015, size=200).cumprod() * 2500
        sig = engine.generate_signal(prices, symbol="TEST")
        print(f"\n  Signal: {sig['action']} conf={sig['confidence']:.3f} "
              f"regime={sig.get('regime_name','?')}")
        print(f"  Engine: {sig['engine']}")
    else:
        print("  No model found — run 'python autotrainer.py --train' first")
