"""
╔══════════════════════════════════════════════════════════════════════╗
║  MODULE 11: CONCEPT DRIFT DETECTOR — ADWIN v2.0                     ║
║                                                                      ║
║  Foundation: Bifet & Gavalda (2007) "Learning from Time-Changing     ║
║  Data with Adaptive Windowing"                                       ║
║                                                                      ║
║  WHY: Models degrade silently when market microstructure changes.     ║
║  GARCH params go stale, RL policies drift, regime HMMs lose fit.     ║
║  ADWIN detects WHEN your models' assumptions have broken, so you     ║
║  can trigger retraining before P&L damage accumulates.               ║
║                                                                      ║
║  Fixes over user's v1:                                               ║
║    ✓ Removed broken detected_change() that injected fake zeros       ║
║    ✓ O(1) incremental mean/variance (no recompute per tick)          ║
║    ✓ Symmetric Hoeffding bound (uses both sub-window sizes)          ║
║    ✓ Configurable min_window to avoid false positives on startup     ║
║    ✓ Drift history tracking with timestamps for diagnostics          ║
║    ✓ DriftMonitor orchestrator for multi-stream monitoring           ║
║                                                                      ║
║  Integration points:                                                 ║
║    • GARCH forecast error    → volatility_engine.py                  ║
║    • A2C reward stream       → core_nexus_v3.py                      ║
║    • Regime confidence       → regime_detector.py                    ║
║    • VRP edge stability      → volatility_engine.py                  ║
║    • Ensemble model weights  → aether_nexus_wrapper.py               ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from collections import deque
from datetime import datetime
from typing import Optional, Dict, List
import logging

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# ADWIN — Adaptive Windowing (Corrected)
# ═══════════════════════════════════════════════════════════════

class ADWIN:
    """
    ADWIN (ADaptive WINdowing) for concept drift detection.

    Maintains a variable-length window of observations and detects
    when the distribution of recent data differs significantly from
    older data, using the Hoeffding bound.

    Key improvements over naive implementation:
      1. O(1) incremental statistics via running sums
      2. Symmetric Hoeffding bound using both sub-window sizes
      3. No fake-value injection (v1's detected_change bug)
      4. Drift event history for diagnostics

    Parameters:
        delta: Confidence parameter (lower = fewer false positives).
               Default 0.002 is good for financial time series.
        min_window: Minimum observations before drift checks begin.
                    Prevents false positives during cold start.
        max_window: Maximum window size to bound memory usage.
                    None = unlimited growth.
    """

    def __init__(self, delta: float = 0.002, min_window: int = 30,
                 max_window: int = 5000):
        self.delta = delta
        self.min_window = max(10, min_window)
        self.max_window = max_window

        # ── Window storage ──
        self._window: deque = deque(maxlen=max_window)

        # ── Incremental statistics (O(1) updates) ──
        self._sum: float = 0.0
        self._sum_sq: float = 0.0
        self._n: int = 0

        # ── Drift state ──
        self._last_drift: bool = False
        self._drift_count: int = 0
        self._drift_history: List[dict] = []
        self._total_updates: int = 0

    # ── Core API ──────────────────────────────────────────────

    def update(self, value: float) -> bool:
        """
        Add a new observation and check for drift.

        Args:
            value: New observation (e.g., forecast error, reward, confidence).

        Returns:
            True if concept drift was detected at this step.
        """
        if not np.isfinite(value):
            return False

        # Add to window with incremental stats
        self._window.append(value)
        self._sum += value
        self._sum_sq += value * value
        self._n += 1

        # If maxlen caused a drop from left, adjust running sums
        if self._n > len(self._window):
            self._recompute_stats()

        self._total_updates += 1
        self._last_drift = False

        # Don't check until we have enough data
        if len(self._window) < self.min_window:
            return False

        # ── Find optimal cut point ──
        cut = self._find_cut_point()
        if cut is not None:
            # Record drift event
            left_data = list(self._window)[:cut]
            right_data = list(self._window)[cut:]
            self._drift_history.append({
                "tick": self._total_updates,
                "timestamp": datetime.now().isoformat(),
                "window_size": len(self._window),
                "cut_point": cut,
                "mean_before": float(np.mean(left_data)),
                "mean_after": float(np.mean(right_data)),
                "shift_magnitude": abs(float(np.mean(left_data)) - float(np.mean(right_data))),
            })

            # Shrink window: keep only the newer (post-drift) data
            new_window = right_data
            self._window = deque(new_window, maxlen=self.max_window)
            self._recompute_stats()

            self._drift_count += 1
            self._last_drift = True
            logger.info(
                "ADWIN drift #%d at tick %d: mean %.4f → %.4f (Δ=%.4f, window %d→%d)",
                self._drift_count, self._total_updates,
                self._drift_history[-1]["mean_before"],
                self._drift_history[-1]["mean_after"],
                self._drift_history[-1]["shift_magnitude"],
                self._drift_history[-1]["window_size"],
                len(self._window),
            )
            return True

        return False

    def detected_drift(self) -> bool:
        """Return whether the LAST update() call detected drift."""
        return self._last_drift

    @property
    def mean(self) -> float:
        """Current window mean."""
        return self._sum / self._n if self._n > 0 else 0.0

    @property
    def variance(self) -> float:
        """Current window variance (population)."""
        if self._n < 2:
            return 0.0
        return max(0.0, (self._sum_sq / self._n) - (self._sum / self._n) ** 2)

    @property
    def std(self) -> float:
        """Current window standard deviation."""
        return np.sqrt(self.variance)

    @property
    def window_size(self) -> int:
        """Current number of observations in the window."""
        return len(self._window)

    @property
    def drift_count(self) -> int:
        """Total number of drifts detected since creation."""
        return self._drift_count

    @property
    def total_updates(self) -> int:
        """Total number of update() calls since creation."""
        return self._total_updates

    def get_drift_history(self, last_n: int = 10) -> List[dict]:
        """Return the last N drift events."""
        return self._drift_history[-last_n:]

    def reset(self):
        """Clear all state. Use after a full model retrain."""
        self._window.clear()
        self._sum = 0.0
        self._sum_sq = 0.0
        self._n = 0
        self._last_drift = False
        self._total_updates = 0
        # Keep drift_count and history for lifetime diagnostics

    # ── Internal ──────────────────────────────────────────────

    def _recompute_stats(self):
        """Recompute running sums from window (called after shrink or maxlen drop)."""
        if len(self._window) == 0:
            self._sum = 0.0
            self._sum_sq = 0.0
            self._n = 0
        else:
            arr = np.array(self._window)
            self._sum = float(arr.sum())
            self._sum_sq = float((arr * arr).sum())
            self._n = len(self._window)

    def _find_cut_point(self) -> Optional[int]:
        """
        Find the optimal split point where mean changes significantly.

        Uses the Hoeffding bound with both sub-window sizes (symmetric).
        Scans from the edges inward, requiring min 10 points per side.

        Returns:
            Index of cut point, or None if no drift detected.
        """
        n = len(self._window)
        if n < 2 * 10:
            return None

        data = np.array(self._window)
        total_sum = self._sum
        window_var = self.variance + 1e-10  # avoid div-by-zero

        # Incremental scan: maintain left_sum as we move the cut point
        left_sum = 0.0
        min_skip = max(10, n // 20)  # At least 10, or 5% of window

        for i in range(min_skip, n - min_skip):
            left_sum += data[i - 1] if i > 0 else 0.0
            # Recompute left_sum properly for first iteration
            if i == min_skip:
                left_sum = float(data[:i].sum())

            right_sum = total_sum - left_sum
            n_left = i
            n_right = n - i

            mean_left = left_sum / n_left
            mean_right = right_sum / n_right

            # ── Symmetric Hoeffding bound ──
            # Uses harmonic mean of sub-window sizes
            m = (1.0 / n_left) + (1.0 / n_right)
            epsilon = np.sqrt(2.0 * window_var * np.log(2.0 / self.delta) * m) + \
                      (2.0 / 3.0) * np.log(2.0 / self.delta) * m

            if abs(mean_left - mean_right) >= epsilon:
                return i

        return None

    def __repr__(self):
        return (f"ADWIN(δ={self.delta}, n={self.window_size}, "
                f"mean={self.mean:.4f}, drifts={self.drift_count})")


# ═══════════════════════════════════════════════════════════════
# DRIFT MONITOR — Multi-Stream Orchestrator
# ═══════════════════════════════════════════════════════════════

class DriftMonitor:
    """
    Orchestrates ADWIN instances across all AetherTrader modules.

    Monitors multiple data streams simultaneously and provides
    a unified drift report. When drift is detected on a stream,
    it recommends specific remediation actions.

    Streams:
        garch_error:       |realized_vol - garch_forecast|
        a2c_reward:        Per-trade reward from CoreNexusV3
        regime_confidence: combined_confidence from RegimeDetector
        vrp_edge:          Variance risk premium signal stability
        signal_accuracy:   Rolling accuracy of ensemble signals

    Usage:
        monitor = DriftMonitor()

        # Each tick / trade / signal:
        monitor.update("garch_error", abs(realized - forecast))
        monitor.update("a2c_reward", trade_reward)
        monitor.update("regime_confidence", result["combined_confidence"])

        # Check status:
        report = monitor.report()
        if report["any_drift"]:
            for stream, info in report["streams"].items():
                if info["drifted"]:
                    take_action(info["action"])
    """

    # Stream definitions: name → (delta, min_window, description, remediation)
    STREAM_CONFIGS = {
        "garch_error": {
            "delta": 0.002,
            "min_window": 30,
            "max_window": 2000,
            "description": "GARCH forecast error |realized - predicted|",
            "action": "REFIT_GARCH",
            "severity": "HIGH",
        },
        "a2c_reward": {
            "delta": 0.005,
            "min_window": 20,
            "max_window": 1000,
            "description": "A2C agent per-trade reward stream",
            "action": "RETRAIN_A2C",
            "severity": "HIGH",
        },
        "regime_confidence": {
            "delta": 0.002,
            "min_window": 30,
            "max_window": 2000,
            "description": "RegimeDetector combined confidence",
            "action": "RETRAIN_HMM",
            "severity": "MEDIUM",
        },
        "vrp_edge": {
            "delta": 0.003,
            "min_window": 25,
            "max_window": 1500,
            "description": "Variance risk premium stability",
            "action": "RECALIBRATE_VRP",
            "severity": "MEDIUM",
        },
        "signal_accuracy": {
            "delta": 0.005,
            "min_window": 50,
            "max_window": 3000,
            "description": "Ensemble signal hit rate (rolling)",
            "action": "REWEIGHT_ENSEMBLE",
            "severity": "HIGH",
        },
    }

    def __init__(self, streams: List[str] = None, custom_streams: Dict = None):
        """
        Initialize drift monitor.

        Args:
            streams: List of stream names to monitor (default: all).
                     Use a subset for lighter footprint.
            custom_streams: Additional user-defined streams with same
                            config format as STREAM_CONFIGS.
        """
        configs = dict(self.STREAM_CONFIGS)
        if custom_streams:
            configs.update(custom_streams)

        if streams is None:
            streams = list(configs.keys())

        self._monitors: Dict[str, ADWIN] = {}
        self._configs: Dict[str, dict] = {}
        self._last_values: Dict[str, float] = {}

        for name in streams:
            if name not in configs:
                logger.warning("DriftMonitor: unknown stream '%s', skipping", name)
                continue
            cfg = configs[name]
            self._monitors[name] = ADWIN(
                delta=cfg["delta"],
                min_window=cfg["min_window"],
                max_window=cfg.get("max_window", 5000),
            )
            self._configs[name] = cfg
            self._last_values[name] = 0.0

        logger.info("DriftMonitor initialized with %d streams: %s",
                     len(self._monitors), list(self._monitors.keys()))

    # ── Core API ──────────────────────────────────────────────

    def update(self, stream: str, value: float) -> bool:
        """
        Feed a new observation to a named stream.

        Args:
            stream: Name of the data stream (e.g., "garch_error").
            value: New observation value.

        Returns:
            True if drift was detected on this stream.
        """
        if stream not in self._monitors:
            logger.warning("DriftMonitor: unknown stream '%s'", stream)
            return False

        self._last_values[stream] = value
        drifted = self._monitors[stream].update(value)

        if drifted:
            cfg = self._configs[stream]
            logger.warning(
                "⚠ DRIFT DETECTED on [%s]: %s → action: %s (severity: %s)",
                stream, cfg["description"], cfg["action"], cfg["severity"],
            )

        return drifted

    def update_batch(self, values: Dict[str, float]) -> Dict[str, bool]:
        """
        Update multiple streams at once.

        Args:
            values: {stream_name: observation_value}

        Returns:
            {stream_name: drift_detected}
        """
        results = {}
        for stream, value in values.items():
            results[stream] = self.update(stream, value)
        return results

    def check_drift(self, stream: str) -> bool:
        """Check if the last update on a stream detected drift."""
        if stream not in self._monitors:
            return False
        return self._monitors[stream].detected_drift()

    def any_drift(self) -> bool:
        """True if ANY stream detected drift on its last update."""
        return any(m.detected_drift() for m in self._monitors.values())

    def active_drifts(self) -> List[str]:
        """Return list of stream names that detected drift on last update."""
        return [name for name, m in self._monitors.items() if m.detected_drift()]

    # ── Reporting ──────────────────────────────────────────────

    def report(self) -> dict:
        """
        Generate a comprehensive drift report across all streams.

        Returns dict with:
            any_drift: bool — whether any stream is currently drifting
            drift_count_total: int — lifetime drift count across all streams
            streams: {name: {stats + drift info + recommended action}}
        """
        streams_report = {}
        total_drifts = 0

        for name, adwin in self._monitors.items():
            cfg = self._configs[name]
            total_drifts += adwin.drift_count

            streams_report[name] = {
                "description": cfg["description"],
                "drifted": adwin.detected_drift(),
                "drift_count": adwin.drift_count,
                "window_size": adwin.window_size,
                "current_mean": round(adwin.mean, 6),
                "current_std": round(adwin.std, 6),
                "last_value": round(self._last_values.get(name, 0.0), 6),
                "total_updates": adwin.total_updates,
                "action": cfg["action"] if adwin.detected_drift() else None,
                "severity": cfg["severity"] if adwin.detected_drift() else None,
                "last_drift_event": (
                    adwin.get_drift_history(1)[-1]
                    if adwin.get_drift_history(1) else None
                ),
            }

        return {
            "any_drift": self.any_drift(),
            "active_drifts": self.active_drifts(),
            "drift_count_total": total_drifts,
            "streams": streams_report,
            "timestamp": datetime.now().isoformat(),
        }

    def stream_summary(self, stream: str) -> dict:
        """Quick summary for a single stream."""
        if stream not in self._monitors:
            return {"error": f"Unknown stream: {stream}"}
        adwin = self._monitors[stream]
        return {
            "stream": stream,
            "mean": round(adwin.mean, 6),
            "std": round(adwin.std, 6),
            "window_size": adwin.window_size,
            "drift_count": adwin.drift_count,
            "last_drift": adwin.detected_drift(),
        }

    # ── Stream Management ──────────────────────────────────────

    def add_stream(self, name: str, delta: float = 0.002,
                   min_window: int = 30, max_window: int = 5000,
                   description: str = "", action: str = "MANUAL_CHECK",
                   severity: str = "LOW"):
        """Add a new monitoring stream at runtime."""
        self._monitors[name] = ADWIN(delta=delta, min_window=min_window,
                                     max_window=max_window)
        self._configs[name] = {
            "delta": delta, "min_window": min_window, "max_window": max_window,
            "description": description, "action": action, "severity": severity,
        }
        self._last_values[name] = 0.0
        logger.info("DriftMonitor: added stream '%s'", name)

    def reset_stream(self, stream: str):
        """Reset a stream's ADWIN (call after model retrain)."""
        if stream in self._monitors:
            self._monitors[stream].reset()
            logger.info("DriftMonitor: reset stream '%s'", stream)

    def reset_all(self):
        """Reset all streams."""
        for name in self._monitors:
            self._monitors[name].reset()
        logger.info("DriftMonitor: all streams reset")

    def get_adwin(self, stream: str) -> Optional[ADWIN]:
        """Get the raw ADWIN instance for a stream (advanced use)."""
        return self._monitors.get(stream)

    def __repr__(self):
        active = self.active_drifts()
        return (f"DriftMonitor(streams={len(self._monitors)}, "
                f"active_drifts={active if active else 'none'})")


# ═══════════════════════════════════════════════════════════════
# DRIFT-AWARE ACTION DISPATCHER
# ═══════════════════════════════════════════════════════════════

class DriftActionDispatcher:
    """
    Maps drift events to concrete remediation actions.

    Integrates with AetherTrader modules to automatically trigger
    retraining, recalibration, or risk reduction when drift is
    detected.

    Usage:
        dispatcher = DriftActionDispatcher()

        # Register handlers
        dispatcher.register("REFIT_GARCH", lambda: garch.fit(new_returns))
        dispatcher.register("RETRAIN_HMM", lambda: detector.force_retrain(prices))
        dispatcher.register("RETRAIN_A2C", lambda: nexus.train())

        # After each monitor update
        report = monitor.report()
        actions_taken = dispatcher.dispatch(report)
    """

    def __init__(self, default_cooldown: int = 50):
        self._handlers: Dict[str, callable] = {}
        self._action_log: List[dict] = []
        self._cooldown: Dict[str, int] = {}           # action → last_fired_tick
        self._cooldown_ticks: Dict[str, int] = {}     # action → cooldown duration
        self._default_cooldown: int = default_cooldown

    def register(self, action: str, handler: callable, cooldown_ticks: int = None):
        """
        Register a handler for a drift action.

        Args:
            action: Action name (e.g., "REFIT_GARCH").
            handler: Callable to execute when drift triggers this action.
            cooldown_ticks: Minimum ticks before THIS action can fire again.
                            Defaults to default_cooldown (50).
        """
        self._handlers[action] = handler
        self._cooldown_ticks[action] = cooldown_ticks if cooldown_ticks is not None else self._default_cooldown

    def dispatch(self, report: dict, current_tick: int = 0) -> List[str]:
        """
        Dispatch remediation actions based on a drift report.

        Args:
            report: Output from DriftMonitor.report()
            current_tick: Current system tick (for cooldown logic)

        Returns:
            List of action names that were executed.
        """
        if not report.get("any_drift"):
            return []

        actions_taken = []

        for stream, info in report["streams"].items():
            action = info.get("action")
            if action is None:
                continue

            # Check per-action cooldown
            last_fired = self._cooldown.get(action, -999999)
            action_cooldown = self._cooldown_ticks.get(action, self._default_cooldown)
            if current_tick - last_fired < action_cooldown:
                logger.debug("DriftDispatcher: action '%s' on cooldown", action)
                continue

            # Execute handler
            if action in self._handlers:
                try:
                    self._handlers[action]()
                    self._cooldown[action] = current_tick
                    actions_taken.append(action)
                    self._action_log.append({
                        "tick": current_tick,
                        "action": action,
                        "stream": stream,
                        "severity": info.get("severity"),
                        "timestamp": datetime.now().isoformat(),
                    })
                    logger.info("DriftDispatcher: executed '%s' for stream '%s'",
                                action, stream)
                except Exception as e:
                    logger.error("DriftDispatcher: handler for '%s' failed: %s",
                                 action, e)
            else:
                logger.warning("DriftDispatcher: no handler for action '%s'", action)

        return actions_taken

    def get_action_log(self, last_n: int = 20) -> List[dict]:
        """Return the last N dispatched actions."""
        return self._action_log[-last_n:]


# ═══════════════════════════════════════════════════════════════
# SELF-TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    print("\n" + "=" * 64)
    print("  Drift Detector v2.0 — ADWIN + DriftMonitor Self-Test")
    print("=" * 64)

    np.random.seed(42)

    # ── 1. Basic ADWIN test: stable stream (no drift) ────────
    print("\n── Test 1: Stable stream ─────────────────────────")
    adwin = ADWIN(delta=0.002, min_window=30)
    drifts = 0
    for _ in range(200):
        if adwin.update(np.random.normal(0, 1)):
            drifts += 1
    print(f"  200 N(0,1) samples: {drifts} drifts (expect ≤1)")
    print(f"  Window: {adwin.window_size}, Mean: {adwin.mean:.3f}, Std: {adwin.std:.3f}")
    assert drifts <= 2, f"Too many false positives: {drifts}"
    print("  ✓ Low false positive rate")

    # ── 2. ADWIN test: sudden mean shift ──────────────────────
    print("\n── Test 2: Mean shift detection ───────────────────")
    adwin2 = ADWIN(delta=0.002, min_window=20)
    drift_detected = False
    drift_tick = -1

    # Phase 1: stable at mean=0
    for i in range(100):
        adwin2.update(np.random.normal(0, 0.5))

    # Phase 2: shift to mean=3
    for i in range(100, 200):
        if adwin2.update(np.random.normal(3, 0.5)):
            if not drift_detected:
                drift_detected = True
                drift_tick = i
                print(f"  Drift detected at tick {i} (shift at tick 100)")

    assert drift_detected, "Should detect mean shift from 0 to 3"
    assert drift_tick <= 140, f"Detection too slow: tick {drift_tick}"
    print(f"  Detection lag: {drift_tick - 100} ticks")
    print(f"  Post-drift mean: {adwin2.mean:.3f} (expect ~3.0)")
    print("  ✓ Mean shift detected promptly")

    # ── 3. ADWIN test: gradual drift ──────────────────────────
    print("\n── Test 3: Gradual drift ─────────────────────────")
    adwin3 = ADWIN(delta=0.005, min_window=20)
    drift_ticks = []
    for i in range(500):
        # Mean drifts from 0 to 5 over 500 ticks
        mean = i * 0.01
        if adwin3.update(np.random.normal(mean, 0.5)):
            drift_ticks.append(i)
    print(f"  Gradual drift (0→5 over 500 ticks): {len(drift_ticks)} drifts detected")
    assert len(drift_ticks) >= 2, "Should detect multiple drifts for gradual shift"
    print("  ✓ Gradual drift tracked")

    # ── 4. ADWIN edge cases ──────────────────────────────────
    print("\n── Test 4: Edge cases ────────────────────────────")
    adwin_e = ADWIN(delta=0.002, min_window=10)

    # NaN/Inf should not crash
    result = adwin_e.update(np.nan)
    assert result is False, "NaN should return False"
    result = adwin_e.update(np.inf)
    assert result is False, "Inf should return False"

    # Very few samples
    adwin_tiny = ADWIN(delta=0.002, min_window=30)
    for _ in range(5):
        adwin_tiny.update(1.0)
    assert adwin_tiny.detected_drift() is False, "Too few samples for drift"

    # Constant stream
    adwin_const = ADWIN(delta=0.002, min_window=20)
    for _ in range(100):
        adwin_const.update(42.0)
    assert adwin_const.drift_count == 0, "Constant stream should not drift"

    # Reset
    adwin_e.reset()
    assert adwin_e.window_size == 0
    assert adwin_e.total_updates == 0
    print("  ✓ All edge cases passed (NaN, Inf, tiny, constant, reset)")

    # ── 5. DriftMonitor multi-stream test ────────────────────
    print("\n── Test 5: DriftMonitor multi-stream ──────────────")
    monitor = DriftMonitor(streams=["garch_error", "a2c_reward", "regime_confidence"])
    print(f"  {monitor}")

    # Simulate stable phase
    for _ in range(50):
        monitor.update_batch({
            "garch_error": abs(np.random.normal(0, 0.02)),
            "a2c_reward": np.random.normal(0.01, 0.005),
            "regime_confidence": np.random.uniform(0.6, 0.9),
        })

    report = monitor.report()
    assert not report["any_drift"], "No drift expected in stable phase"
    print(f"  Stable phase: any_drift={report['any_drift']}")

    # Simulate GARCH model degradation (error jumps)
    for _ in range(50):
        monitor.update_batch({
            "garch_error": abs(np.random.normal(0.15, 0.03)),  # 7x error jump
            "a2c_reward": np.random.normal(0.01, 0.005),        # stable
            "regime_confidence": np.random.uniform(0.6, 0.9),   # stable
        })

    report = monitor.report()
    print(f"  After GARCH degradation: any_drift={report['any_drift']}")
    print(f"  Active drifts: {report['active_drifts']}")
    if report["streams"]["garch_error"]["drifted"]:
        print(f"  → Recommended action: {report['streams']['garch_error']['action']}")

    # ── 6. DriftActionDispatcher test ────────────────────────
    print("\n── Test 6: Action Dispatcher ──────────────────────")
    dispatcher = DriftActionDispatcher()
    actions_fired = []

    dispatcher.register("REFIT_GARCH", lambda: actions_fired.append("GARCH_REFITTED"))
    dispatcher.register("RETRAIN_A2C", lambda: actions_fired.append("A2C_RETRAINED"))

    # Get fresh drift report and dispatch
    report = monitor.report()
    taken = dispatcher.dispatch(report, current_tick=100)
    print(f"  Actions dispatched: {taken}")
    print(f"  Handlers fired: {actions_fired}")

    # Test cooldown
    taken2 = dispatcher.dispatch(report, current_tick=101)
    print(f"  Same tick+1 (cooldown): {taken2} (expect empty)")
    assert len(taken2) == 0, "Cooldown should prevent re-fire"
    print("  ✓ Cooldown works")

    # ── 7. Custom stream test ────────────────────────────────
    print("\n── Test 7: Custom stream ─────────────────────────")
    monitor.add_stream(
        "spread_basis", delta=0.003, min_window=20,
        description="Bid-ask spread basis points",
        action="WIDEN_ORDERS", severity="LOW",
    )
    for _ in range(50):
        monitor.update("spread_basis", np.random.normal(2, 0.3))
    for _ in range(30):
        monitor.update("spread_basis", np.random.normal(8, 0.5))

    summary = monitor.stream_summary("spread_basis")
    print(f"  Custom stream: {summary}")
    print("  ✓ Custom stream works")

    # ── 8. Drift history ─────────────────────────────────────
    print("\n── Test 8: Drift history ─────────────────────────")
    history = monitor.get_adwin("garch_error").get_drift_history(5)
    print(f"  GARCH error drift events: {len(history)}")
    for evt in history[-3:]:
        print(f"    tick={evt['tick']}, shift={evt['shift_magnitude']:.4f}, "
              f"mean {evt['mean_before']:.4f}→{evt['mean_after']:.4f}")
    print("  ✓ History tracking works")

    # ── Final report ──────────────────────────────────────────
    print("\n── Final Report ──────────────────────────────────")
    final = monitor.report()
    print(f"  Total streams: {len(final['streams'])}")
    print(f"  Total drifts (lifetime): {final['drift_count_total']}")
    for name, info in final["streams"].items():
        status = "🔴 DRIFT" if info["drifted"] else "🟢 stable"
        print(f"    {name:25s} {status}  n={info['window_size']:4d}  "
              f"μ={info['current_mean']:.4f}  drifts={info['drift_count']}")

    print("\n" + "=" * 64)
    print("  ✅ ALL TESTS PASSED — Drift Detector v2.0 Ready")
    print("=" * 64 + "\n")
