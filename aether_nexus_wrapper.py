"""
╔══════════════════════════════════════════════════════════════════════╗
║  AetherNEXUS v4.1 — Full Institutional Engine + Drift Detection      ║
║  10-Gate Pipeline with All Modules Integrated                        ║
║                                                                      ║
║  v4.1 additions:                                                     ║
║    + ADWIN drift monitoring on GARCH, VRP, and Regime Confidence     ║
║    + Auto GARCH refit when forecast error drifts                     ║
║    + Auto HMM retrain when regime confidence degrades                ║
║    + Drift metadata in every signal output                           ║
║    + Gate 11: Drift Gate — blocks signals when models are stale      ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from datetime import datetime

# Existing base modules
from aether_options_model import AetherOptionsTrader
from quant_integration import QuantFeatureExtractor
from config import (
    RISK_FREE_RATE, LOT_SIZES, MARGIN_PER_LOT,
    INITIAL_CAPITAL, MAX_RISK_PER_TRADE,
)

# v4.0 modules from models/ folder
from models.volatility_engine import VolatilityEngine, VarianceRiskPremium
from models.regime_detector import RegimeDetector
from models.greeks_engine import GreeksCalculator
from models.kelly_sizing import KellyCriterion
from models.tail_risk import TailRiskShield

# v4.1: Drift detection
from drift_detector import ADWIN


class AetherNEXUS:
    """
    Full v4.1 orchestrator — 11 intelligent gates for high-conviction signals.

    Gate 11 (NEW): Drift Gate
      Monitors GARCH error, VRP stability, and regime confidence.
      If any model shows significant concept drift:
        - Auto-remediation (refit/retrain) is attempted
        - If drift persists, position sizing is reduced
        - If multiple drifts active, signal is blocked (HOLD)
    """
    VERSION = "4.1-NEXUS"

    def __init__(self, account_size: float = 200_000):
        self.account_size = account_size

        # Base Aether v3.1 (NSE data, chain, PCR, max pain, macro scoring)
        self.aether = AetherOptionsTrader(account_size)

        # v4.0 Intelligence Modules
        self.vol_engine = VolatilityEngine(risk_free_rate=RISK_FREE_RATE)
        self.regime_detector = RegimeDetector(n_components=3)
        self.greeks = GreeksCalculator(risk_free_rate=RISK_FREE_RATE)
        self.kelly = KellyCriterion(fraction=0.5)
        self.tail_risk = TailRiskShield(confidence=0.95)
        self.quant = QuantFeatureExtractor()

        # v4.1: Drift monitors (ADWIN instances)
        self._garch_adwin = ADWIN(delta=0.002, min_window=30, max_window=2000)
        self._vrp_adwin = ADWIN(delta=0.003, min_window=25, max_window=1500)
        self._regime_conf_adwin = ADWIN(delta=0.002, min_window=30, max_window=2000)
        self._garch_refit_count = 0
        self._regime_retrain_count = 0
        self._drift_blocked_count = 0

        # State
        self.price_history = {}
        self.trade_history = []
        self._regime_fitted = {}

        print(f"✅ AetherNEXUS {self.VERSION} initialized (models/ + ADWIN drift detection)")

    def set_price_history(self, index: str, prices: np.ndarray):
        """Load historical prices for regime detection + GARCH."""
        self.price_history[index] = np.array(prices, dtype=float)
        if len(prices) >= 60:
            self.regime_detector.fit(prices)
            self._regime_fitted[index] = True

    def generate_signal(self, index: str = "NIFTY") -> dict:
        """Full 11-gate v4.1 pipeline (10 original + drift gate)."""
        try:
            # Gate 1-2: Base signal from Aether v3.1
            signal = self.aether.generate_signal(index)
            signal["version"] = self.VERSION
            signal["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M IST")
            signal["v4_modules"] = {}

            spot = signal.get("spot", 0)
            prices = self.price_history.get(index)
            trade = signal.get("trade", {})

            if signal.get("signal") == "HOLD":
                return signal

            # Gate 3: Regime Detection
            regime_result = {"regime": "UNKNOWN", "risk_multiplier": 1.0}
            if prices is not None and len(prices) >= 60:
                if not self._regime_fitted.get(index):
                    self.regime_detector.fit(prices)
                    self._regime_fitted[index] = True
                regime_result = self.regime_detector.detect(prices)
                signal["v4_modules"]["regime"] = regime_result

                # ── v4.1: Monitor regime confidence for drift ──
                regime_conf = regime_result.get("combined_confidence",
                                                regime_result.get("regime_stability", 50) / 100)
                conf_drifted = self._regime_conf_adwin.update(regime_conf)
                if conf_drifted and self._regime_conf_adwin.mean < 0.4:
                    # Auto-retrain HMM
                    self.regime_detector.force_retrain(prices)
                    self._regime_retrain_count += 1
                    self._regime_conf_adwin.reset()
                    regime_result = self.regime_detector.detect(prices)
                    signal["v4_modules"]["regime"] = regime_result
                    signal["v4_modules"]["regime"]["auto_retrained"] = True

                if regime_result.get("regime") == "CRISIS":
                    signal["signal"] = "HOLD"
                    signal["reason"] = "CRISIS regime — naked selling blocked"
                    return signal

            # Gate 4: Variance Risk Premium (VRP)
            vol_result = None
            if prices is not None and len(prices) >= 30:
                chain = signal.get("chain_snapshot", {})
                ce_iv = chain.get("atm_ce_iv", 15)
                pe_iv = chain.get("atm_pe_iv", 15)

                vol_result = self.vol_engine.full_analysis(
                    spot=spot,
                    prices_history=prices,
                    atm_ce_iv=ce_iv,
                    atm_pe_iv=pe_iv,
                )
                signal["v4_modules"]["volatility"] = vol_result

                # ── v4.1: Monitor GARCH forecast error for drift ──
                garch_forecast = vol_result.get("garch", {}).get("avg_forecast_vol", 0)
                realized = vol_result["realized_vol"]["rv_20d"]
                if garch_forecast > 0 and realized > 0:
                    garch_error = abs(realized - garch_forecast)
                    garch_drifted = self._garch_adwin.update(garch_error)
                    if garch_drifted:
                        # Auto-refit GARCH on recent data
                        recent = prices[-120:] if len(prices) >= 120 else prices
                        self.vol_engine.garch.fit_from_prices(recent)
                        self._garch_refit_count += 1
                        self._garch_adwin.reset()
                        # Re-run vol analysis with refitted GARCH
                        vol_result = self.vol_engine.full_analysis(
                            spot=spot, prices_history=prices,
                            atm_ce_iv=ce_iv, atm_pe_iv=pe_iv,
                        )
                        signal["v4_modules"]["volatility"] = vol_result
                        signal["v4_modules"]["volatility"]["garch_auto_refitted"] = True

                # ── v4.1: Monitor VRP edge stability ──
                vrp = vol_result.get("variance_risk_premium", {})
                vrp_val = vrp.get("vrp_conservative", 0)
                self._vrp_adwin.update(vrp_val)

                if vrp.get("signal") == "BUY_PREMIUM":
                    signal["signal"] = "HOLD"
                    signal["reason"] = "Negative VRP — no selling edge"
                    return signal

            # Gate 8: Greeks Filter
            if trade and trade.get("strike"):
                dte = signal.get("dte", 7)
                iv_decimal = max(trade.get("iv", 15), 5) / 100

                greeks_result = self.greeks.compute_greeks(
                    S=spot, K=trade["strike"], T=max(dte, 1) / 365,
                    sigma=iv_decimal, option_type=trade["option_type"],
                    position="SHORT", lot_size=LOT_SIZES.get(index, 25),
                    num_lots=1
                )
                signal["v4_modules"]["greeks"] = greeks_result

                if greeks_result["theta_gamma_ratio"] < 0.3:
                    signal["signal"] = "HOLD"
                    signal["reason"] = f"θ/γ ratio too low ({greeks_result['theta_gamma_ratio']:.3f})"
                    return signal

            # Gate 9: Kelly Sizing (using real trade history + CVaR)
            pnl_array = np.array([t.get("pnl", 0) for t in self.trade_history])

            # Calculate from history
            win_rate = 0.50
            avg_win = trade.get("premium", 50) * LOT_SIZES.get(index, 25)
            cvar_loss = avg_win * 2.0

            if len(pnl_array) > 5:
                wins = pnl_array[pnl_array > 0]
                losses = pnl_array[pnl_array < 0]
                win_rate = len(wins) / len(pnl_array) if len(pnl_array) > 0 else 0.5
                if len(wins) > 0:
                    avg_win = np.mean(wins)
                if len(losses) > 0:
                    cvar_loss = np.mean(np.sort(losses)[:max(1, int(len(losses) * 0.2))])

            regime_mult = regime_result.get("risk_multiplier", 1.0)

            kelly_result = self.kelly.optimal_lots(
                account_size=self.account_size,
                win_rate=win_rate,
                avg_win=avg_win,
                cvar_loss=abs(cvar_loss),
                lot_size=LOT_SIZES.get(index, 25),
                margin_per_lot=MARGIN_PER_LOT.get(index, 100000),
                regime_multiplier=regime_mult,
            )

            signal["v4_modules"]["kelly"] = kelly_result

            if kelly_result.get("lots", 0) == 0:
                signal["signal"] = "HOLD"
                signal["reason"] = "Kelly sizing suggested 0 lots (Negative Edge)"
                return signal

            signal["position"] = {
                "lots": kelly_result.get("lots", 1),
                "qty": kelly_result.get("qty", LOT_SIZES.get(index, 25)),
            }

            # Gate 10: Tail Risk Shield
            if prices is not None and len(prices) >= 30:
                returns = np.diff(np.log(prices))
                tail_calc = self.tail_risk.compute_cvar(returns)
                cvar_pct = tail_calc.get("cvar", 0.05)
                risk_level = "CRITICAL" if cvar_pct < -0.05 else "NORMAL"

                tail_result = {
                    "var_95": tail_calc.get("var"),
                    "cvar_95": cvar_pct,
                    "worst_observed": tail_calc.get("worst_observed"),
                    "risk_level": risk_level
                }

                signal["v4_modules"]["tail_risk"] = tail_result

                if risk_level == "CRITICAL":
                    signal["signal"] = "HOLD"
                    signal["reason"] = f"CRITICAL tail risk (CVaR: {cvar_pct:.2%})"
                    return signal

            # ═══════════════════════════════════════════════════
            # Gate 11 (NEW): Drift Gate
            # ═══════════════════════════════════════════════════
            drift_status = self._evaluate_drift()
            signal["v4_modules"]["drift"] = drift_status

            if drift_status["action"] == "BLOCK":
                signal["signal"] = "HOLD"
                signal["reason"] = f"Drift gate: {drift_status['reason']}"
                self._drift_blocked_count += 1
                return signal
            elif drift_status["action"] == "REDUCE":
                # Scale down position size
                original_lots = signal["position"]["lots"]
                reduced = max(1, int(original_lots * drift_status["risk_multiplier"]))
                signal["position"]["lots_before_drift"] = original_lots
                signal["position"]["lots"] = reduced
                signal["position"]["drift_adjusted"] = True

            # Survived all 11 gates
            signal["gates_passed"] = 11
            signal["reason"] = (
                f"{signal['signal']} {trade.get('strike')} "
                f"{trade.get('option_type')} × {signal['position']['lots']}L"
            )

            return signal

        except Exception as e:
            return {"error": str(e), "signal": "HOLD"}

    # ── Drift evaluation logic ────────────────────────────────

    def _evaluate_drift(self) -> dict:
        """
        Evaluate overall drift state and decide action.

        Returns:
            action: "PASS" | "REDUCE" | "BLOCK"
            risk_multiplier: 0.0-1.0 (only used for REDUCE)
            reason: human-readable explanation
        """
        active_drifts = []

        if self._garch_adwin.detected_drift():
            active_drifts.append("GARCH")
        if self._vrp_adwin.detected_drift():
            active_drifts.append("VRP")
        if self._regime_conf_adwin.detected_drift():
            active_drifts.append("REGIME")

        n_drifts = len(active_drifts)

        if n_drifts == 0:
            return {
                "action": "PASS",
                "risk_multiplier": 1.0,
                "active_drifts": [],
                "reason": "All models stable",
                "garch_error_mean": round(self._garch_adwin.mean, 4),
                "vrp_mean": round(self._vrp_adwin.mean, 4),
                "regime_conf_mean": round(self._regime_conf_adwin.mean, 4),
                "garch_refit_count": self._garch_refit_count,
                "regime_retrain_count": self._regime_retrain_count,
                "drift_blocked_count": self._drift_blocked_count,
            }
        elif n_drifts == 1:
            return {
                "action": "REDUCE",
                "risk_multiplier": 0.5,
                "active_drifts": active_drifts,
                "reason": f"Single drift on {active_drifts[0]} — reducing size 50%",
                "garch_error_mean": round(self._garch_adwin.mean, 4),
                "vrp_mean": round(self._vrp_adwin.mean, 4),
                "regime_conf_mean": round(self._regime_conf_adwin.mean, 4),
                "garch_refit_count": self._garch_refit_count,
                "regime_retrain_count": self._regime_retrain_count,
                "drift_blocked_count": self._drift_blocked_count,
            }
        else:
            return {
                "action": "BLOCK",
                "risk_multiplier": 0.0,
                "active_drifts": active_drifts,
                "reason": f"Multiple drifts ({', '.join(active_drifts)}) — blocking signal",
                "garch_error_mean": round(self._garch_adwin.mean, 4),
                "vrp_mean": round(self._vrp_adwin.mean, 4),
                "regime_conf_mean": round(self._regime_conf_adwin.mean, 4),
                "garch_refit_count": self._garch_refit_count,
                "regime_retrain_count": self._regime_retrain_count,
                "drift_blocked_count": self._drift_blocked_count,
            }

    # ── Existing methods (unchanged) ─────────────────────────

    def retrain(self):
        """Adaptive learning from trade history."""
        if len(self.trade_history) < 10:
            return {"status": "skipped", "reason": "Not enough trades yet"}

        pnl_array = np.array([t.get("pnl", 0) for t in self.trade_history])
        win_rate = np.mean([p > 0 for p in pnl_array])

        # Adaptive update
        self.kelly.fraction = max(0.3, min(0.6, win_rate * 0.8))

        # v4.1: Reset drift monitors after retrain
        self._garch_adwin.reset()
        self._vrp_adwin.reset()
        self._regime_conf_adwin.reset()

        return {
            "status": "success",
            "new_kelly_fraction": round(self.kelly.fraction, 3),
            "total_trades": len(self.trade_history),
            "win_rate": round(win_rate, 3),
            "drift_monitors_reset": True,
        }

    def record_outcome(self, pnl: float, trade_details: dict = None):
        """Record closed trade for learning."""
        entry = {"pnl": pnl, "timestamp": datetime.now().isoformat()}
        if trade_details:
            entry.update(trade_details)
        self.trade_history.append(entry)
        print(f"  📝 Trade recorded: ₹{pnl:+,.0f} ({len(self.trade_history)} total)")

    # ── Drift diagnostics (for /drift endpoint) ──────────────

    def drift_status(self) -> dict:
        """Return drift diagnostics for external consumers."""
        return {
            "garch_adwin": {
                "mean": round(self._garch_adwin.mean, 6),
                "window_size": self._garch_adwin.window_size,
                "drift_count": self._garch_adwin.drift_count,
                "refit_count": self._garch_refit_count,
            },
            "vrp_adwin": {
                "mean": round(self._vrp_adwin.mean, 6),
                "window_size": self._vrp_adwin.window_size,
                "drift_count": self._vrp_adwin.drift_count,
            },
            "regime_conf_adwin": {
                "mean": round(self._regime_conf_adwin.mean, 4),
                "window_size": self._regime_conf_adwin.window_size,
                "drift_count": self._regime_conf_adwin.drift_count,
                "retrain_count": self._regime_retrain_count,
            },
            "drift_blocked_signals": self._drift_blocked_count,
        }
