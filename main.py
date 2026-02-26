"""
╔══════════════════════════════════════════════════════════════╗
║  MIME Trading System — Main API Server v2.2                  ║
║  Connects: Aether + Core Nexus + QuantEngine + Backtester   ║
║            + AetherNEXUS v4.0 + Drift Detection v2.0        ║
║            + MacroGuard v3.4 (Global Risk Engine)            ║
║  All modules integrated, no import collisions               ║
║                                                              ║
║  v2.2 additions:                                             ║
║    + MacroGuard global macro risk engine                     ║
║    + /macro endpoint for macro risk dashboard                ║
║    + Macro multiplier applied to all signal endpoints        ║
║    + Combined risk chain: Signal → Drift → Macro → Size     ║
║                                                              ║
║  v2.1 additions:                                             ║
║    + ADWIN concept drift detection across all subsystems     ║
║    + /drift endpoint for drift monitoring dashboard          ║
║    + /drift/{stream} endpoint for per-stream details         ║
║    + Auto risk-reduction when drifts are active              ║
║    + GARCH auto-refit, HMM auto-retrain on drift triggers   ║
╚══════════════════════════════════════════════════════════════╝
"""

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from datetime import datetime
from typing import Dict
import numpy as np

# ── Imports (matched to actual repo structure) ───────────────
# All files live at repo root — NO traders/ subfolder
from config import ALL_SYMBOLS, INITIAL_CAPITAL
from aether_options_model import AetherOptionsTrader
from core_nexus_v3 import CoreNexusV3
##from ecs_crypto_model import ECSCryptoModel##
try:
    from ecs_crypto_model import LiveTrader as ECSCryptoModel
except ImportError:
    ECSCryptoModel = None
from quant_integration import QuantFeatureExtractor
from data_fetcher import DataFetcher
from risk_manager import RiskManager, DrawdownRecovery, SectorLimiter, PositionRampUp
from spot_trader import SpotTrader
from options_trader import OptionsTrader
from paper_trader import get_paper_trader
from paper_scheduler import start_scheduler
from aether_nexus_wrapper import AetherNEXUS
from backtester import SpotBacktester, OptionsBacktester

# ── Drift Detection (v2.0) ──────────────────────────────────
from drift_detector import DriftMonitor, DriftActionDispatcher
from drift_integration import (
    DriftAwareVolatilityEngine,
    DriftAwareCoreNexus,
    DriftAwareRegimeDetector,
)

# ── MacroGuard (v3.3) — Global Macro Risk Engine ─────────────
from macro_guard import MacroGuard

app = FastAPI(title="MIME Trading System", version="3.1")

# ── Initialize All Engines ───────────────────────────────────
data = DataFetcher()
risk = RiskManager(INITIAL_CAPITAL)
aether = AetherOptionsTrader(account_size=200_000)
##ecs_crypto = ECSCryptoModel() ## 
ecs_crypto = ECSCryptoModel() if ECSCryptoModel else None
quant = QuantFeatureExtractor()
spot_trader = SpotTrader()
options_trader = OptionsTrader()

# ── Drift-Aware Engines (replace vanilla versions) ──────────
nexus = DriftAwareCoreNexus()                          # replaces CoreNexusV3()
drift_vol = DriftAwareVolatilityEngine()               # standalone drift-aware vol
nexus_v4 = AetherNEXUS(account_size=200_000)           # v4 now has internal drift

# ── MacroGuard Engine ────────────────────────────────────────
macro_guard = MacroGuard()

# ── Enhanced Risk Controls (v2.3) ────────────────────────────
dd_recovery = DrawdownRecovery()       # FIX 1: DD halt + recovery
sector_limiter = SectorLimiter()       # FIX 2: Sector concentration limits
position_rampup = PositionRampUp()     # FIX 3: Gradual position scaling

# ── Central Drift Monitor (portfolio-level streams) ─────────
drift_monitor = DriftMonitor(streams=[])
drift_monitor.add_stream(
    "portfolio_pnl", delta=0.003, min_window=30,
    description="Portfolio daily P&L stream",
    action="REDUCE_EXPOSURE", severity="HIGH",
)
drift_monitor.add_stream(
    "execution_slippage", delta=0.005, min_window=40,
    description="Trade execution slippage in bps",
    action="WIDEN_LIMITS", severity="MEDIUM",
)

# ── Drift Action Dispatcher ─────────────────────────────────
drift_dispatcher = DriftActionDispatcher()

# Global risk multiplier affected by drift
_global_drift_risk_mult = 1.0

def _reduce_risk_on_drift():
    global _global_drift_risk_mult
    _global_drift_risk_mult = max(0.25, _global_drift_risk_mult - 0.25)
    print(f"⚠ Drift risk reduction → multiplier now {_global_drift_risk_mult:.2f}")

def _recover_risk():
    """Call periodically (e.g., on /drift/recover) to restore risk after drift resolves."""
    global _global_drift_risk_mult
    _global_drift_risk_mult = min(1.0, _global_drift_risk_mult + 0.25)

drift_dispatcher.register("REDUCE_EXPOSURE", _reduce_risk_on_drift, cooldown_ticks=100)
drift_dispatcher.register("WIDEN_LIMITS",
    lambda: print("⚠ Execution slippage drift — consider widening limit orders"),
    cooldown_ticks=200,
)

# Tick counter for dispatcher cooldowns
_system_tick = 0

# Cache for macro multiplier (per-sector, avoids redundant fetches within same request cycle)
_macro_cache: Dict[str, dict] = {}  # sector → {"multiplier": float, "last_update": datetime}
_macro_cache_default = {"multiplier": 1.0, "last_update": None}


# ══════════════════════════════════════════════════════════════
# HELPER: Combined Risk Multiplier
# ══════════════════════════════════════════════════════════════

async def _get_macro_mult(symbol: str) -> float:
    """Fetch sector-aware macro multiplier with per-sector caching."""
    global _macro_cache
    from macro_guard import resolve_sector
    sector = resolve_sector(symbol)
    now = datetime.now()

    # Check sector-specific cache
    cached = _macro_cache.get(sector)
    if cached and cached["last_update"] and (now - cached["last_update"]).total_seconds() < 60:
        return cached["multiplier"]

    try:
        mult = await macro_guard.get_multiplier(symbol)
        _macro_cache[sector] = {"multiplier": mult, "last_update": now}
        return mult
    except Exception:
        return _macro_cache.get(sector, _macro_cache_default)["multiplier"]


def _combined_risk_mult(drift_mult: float, macro_mult: float) -> float:
    """Combine drift and macro multipliers. Floor at 0.10 to never fully zero out."""
    return max(0.10, drift_mult * macro_mult)


# ══════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>MIME Trading System</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <style>body { background: #0f172a; color: #e2e8f0; font-family: system-ui; }</style>
    </head>
    <body class="p-8 max-w-4xl mx-auto">
        <h1 class="text-4xl font-bold mb-2">MIME Trading System</h1>
        <p class="text-emerald-400 mb-8">Core Nexus v4.0 (A2C-Primary, LONG-Only) + QuantEngine + MacroGuard v3.5 + Drift v2.0 + DD Recovery + Sector Limits + Ramp-Up</p>

        <div class="grid grid-cols-2 gap-4 mb-8">
            <a href="/signals" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition">
                <h3 class="text-lg font-semibold text-blue-400">/signals</h3>
                <p class="text-sm text-gray-400">Core Nexus + Quant signals (drift + macro aware)</p>
            </a>
            <a href="/aether" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition">
                <h3 class="text-lg font-semibold text-purple-400">/aether</h3>
                <p class="text-sm text-gray-400">Aether options signals (NSE live chain + macro)</p>
            </a>
            <a href="/aether-nexus" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition">
                <h3 class="text-lg font-semibold text-cyan-400">/aether-nexus</h3>
                <p class="text-sm text-gray-400">AetherNEXUS v4.0 — Kelly + Regime + Greeks + Tail + Drift + Macro</p>
            </a>
            <a href="/macro" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition border border-red-500/30">
                <h3 class="text-lg font-semibold text-red-400">/macro</h3>
                <p class="text-sm text-gray-400">🌍 MacroGuard v3.4 — Sector-aware global risk</p>
            </a>
            <a href="/macro/heatmap" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition border border-red-500/30">
                <h3 class="text-lg font-semibold text-red-300">/macro/heatmap</h3>
                <p class="text-sm text-gray-400">🗺️ All-sector risk heatmap + systemic stress</p>
            </a>
            <a href="/drift" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition border border-amber-500/30">
                <h3 class="text-lg font-semibold text-amber-400">/drift</h3>
                <p class="text-sm text-gray-400">⚡ Drift detection dashboard (ADWIN v2.0)</p>
            </a>
            <a href="/quant-features" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition">
                <h3 class="text-lg font-semibold text-yellow-400">/quant-features</h3>
                <p class="text-sm text-gray-400">73-model quant feature extraction</p>
            </a>
            <a href="/ecs-crypto" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition">
                <h3 class="text-lg font-semibold text-orange-400">/ecs-crypto</h3>
                <p class="text-sm text-gray-400">Deribit GEX + Skew for BTC/ETH</p>
            </a>
            <a href="/risk" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition">
                <h3 class="text-lg font-semibold text-red-400">/risk</h3>
                <p class="text-sm text-gray-400">Portfolio risk summary</p>
            </a>
            <a href="/backtest" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition">
                <h3 class="text-lg font-semibold text-green-400">/backtest</h3>
                <p class="text-sm text-gray-400">Run NIFTY backtest</p>
            </a>
            <a href="/paper/status" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition border border-green-500/30">
                <h3 class="text-lg font-semibold text-green-300">📝 /paper/status</h3>
                <p class="text-sm text-gray-400">Paper trading — 30-day live validation</p>
            </a>
            <a href="/health" class="bg-slate-800 p-4 rounded-lg hover:bg-slate-700 transition">
                <h3 class="text-lg font-semibold text-gray-400">/health</h3>
                <p class="text-sm text-gray-400">System health check</p>
            </a>
        </div>

        <p class="text-gray-500 text-sm">Powered by 73 mathematical models (1871-2024) | Actor-Critic RL | NSE Options Analytics | AetherNEXUS v4.0 | ADWIN Drift v2.0 | MacroGuard v3.4</p>
    </body>
    </html>
    """


# ══════════════════════════════════════════════════════════════
# CORE NEXUS SIGNALS (drift + macro aware)
# ══════════════════════════════════════════════════════════════

@app.get("/signals")
async def get_signals():
    """Generate signals using drift-aware Core Nexus v3 with per-symbol macro overlay."""
    global _system_tick
    _system_tick += 1

    try:
        symbols = ALL_SYMBOLS[:10]
        data_dict = data.fetch_multiple(symbols, period="6mo")

        signals = []
        for symbol, df in data_dict.items():
            try:
                p = df["Close"].values
                v = df["Volume"].values if "Volume" in df.columns else None
                signal = nexus.generate_signal(p, v, symbol)

                # Per-symbol macro multiplier (sector-aware)
                macro_mult = await _get_macro_mult(symbol)
                combined_mult = _combined_risk_mult(_global_drift_risk_mult, macro_mult)

                if combined_mult < 1.0:
                    signal["confidence"] = signal.get("confidence", 0) * combined_mult
                    signal["drift_risk_mult"] = _global_drift_risk_mult
                    signal["macro_risk_mult"] = macro_mult
                    signal["combined_risk_mult"] = round(combined_mult, 3)

                signals.append(signal)
            except Exception as e:
                signals.append({"symbol": symbol, "action": "HOLD", "reason": str(e)})

        signals.sort(key=lambda x: x.get("score", 0), reverse=True)

        return {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
            "engine": "CoreNexus v4.0 (A2C-Primary + LONG-Only + Trend/MR Confirmation + ADWIN drift + MacroGuard v3.5)",
            "risk_status": {
                "policy_health": signals[0].get("drift", {}).get("policy_health", "UNKNOWN") if signals else "UNKNOWN",
                "drift_multiplier": _global_drift_risk_mult,
            },
            "signals": signals,
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ══════════════════════════════════════════════════════════════
# AETHER OPTIONS (with macro overlay)
# ══════════════════════════════════════════════════════════════

@app.get("/aether")
async def aether_signals():
    """Aether v3.1 naked options signals (live NSE chain) with macro risk overlay."""
    try:
        macro_mult = await _get_macro_mult("^NSEI")
        combined_mult = _combined_risk_mult(_global_drift_risk_mult, macro_mult)

        nifty = aether.generate_signal("NIFTY")
        bank = aether.generate_signal("BANKNIFTY")

        # Scale position sizes by combined multiplier
        for sig in [nifty, bank]:
            if isinstance(sig, dict) and "lots" in sig:
                original_lots = sig["lots"]
                sig["lots_before_risk_adj"] = original_lots
                sig["lots"] = max(1, int(original_lots * combined_mult))

        return {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
            "engine": "Aether v3.1 + MacroGuard v3.4",
            "risk_status": {
                "drift_multiplier": _global_drift_risk_mult,
                "macro_multiplier": macro_mult,
                "combined_multiplier": round(combined_mult, 3),
            },
            "nifty": nifty,
            "banknifty": bank,
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ══════════════════════════════════════════════════════════════
# AETHER NEXUS v4.0 (drift + macro aware)
# ══════════════════════════════════════════════════════════════

@app.get("/aether-nexus")
async def aether_nexus(index: str = "NIFTY"):
    """AetherNEXUS v4.0 — full institutional engine with drift + macro."""
    global _system_tick
    _system_tick += 1

    try:
        signal = nexus_v4.generate_signal(index)

        # Get combined multiplier
        macro_mult = await _get_macro_mult("^NSEI" if index == "NIFTY" else "^NSEBANK")
        combined_mult = _combined_risk_mult(_global_drift_risk_mult, macro_mult)

        # Apply combined multiplier to final position sizing
        if combined_mult < 1.0 and "position" in signal:
            original_lots = signal["position"].get("lots", 1)
            adjusted_lots = max(1, int(original_lots * combined_mult))
            signal["position"]["lots_before_risk_adj"] = original_lots
            signal["position"]["lots"] = adjusted_lots
            signal["risk_adjusted"] = True
            signal["drift_risk_mult"] = _global_drift_risk_mult
            signal["macro_risk_mult"] = macro_mult
            signal["combined_risk_mult"] = round(combined_mult, 3)

        return {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
            "engine": "AetherNEXUS v4.0 (Kelly + Regime + Greeks + Tail Risk + Drift + Macro)",
            "signal": signal,
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/aether-nexus/retrain")
async def retrain_nexus():
    """Retrain the AetherNEXUS v4.0 model."""
    try:
        result = nexus_v4.retrain()
        return {"status": "retrained", "details": result}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ══════════════════════════════════════════════════════════════
# MACRO GUARD ENDPOINT (NEW in v2.2)
# ══════════════════════════════════════════════════════════════

@app.get("/macro")
async def macro_risk(symbol: str = "^NSEI"):
    """
    MacroGuard v3.4 — Dynamic sector-aware macro risk dashboard.

    Resolves the symbol's sector, then runs 6 gates with sector-specific
    global proxies (IT→NASDAQ, Banks→DAX/S&P, Metals→Gold, etc.)

    Returns per-gate analysis + sector context + global proxy details.
    """
    try:
        report = await macro_guard.full_report(symbol)
        return {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
            "engine": f"MacroGuard v{MacroGuard.VERSION}",
            "report": report,
            "combined_with_drift": {
                "drift_multiplier": _global_drift_risk_mult,
                "macro_multiplier": report["multiplier"],
                "combined_multiplier": round(
                    _combined_risk_mult(_global_drift_risk_mult, report["multiplier"]), 3
                ),
            },
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/macro/heatmap")
async def macro_heatmap():
    """
    Scan ALL sectors independently and return a risk heatmap.
    Shows which sectors are under stress and whether it's systemic.
    """
    try:
        heatmap = await macro_guard.scan_all_sectors()
        return {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
            "engine": f"MacroGuard v{MacroGuard.VERSION}",
            "heatmap": heatmap,
            "drift_multiplier": _global_drift_risk_mult,
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/macro/sizing")
async def macro_sizing(index: str = "NIFTY", base_lots: int = 10):
    """
    MacroGuard position sizing utility.
    Shows how macro risk affects lot sizing for a given index.
    """
    try:
        symbol = "^NSEI" if index == "NIFTY" else "^NSEBANK"
        macro_mult = await macro_guard.get_multiplier(symbol)
        combined_mult = _combined_risk_mult(_global_drift_risk_mult, macro_mult)
        final_lots = macro_guard.calculate_lots(index, base_lots, combined_mult)

        return {
            "index": index,
            "base_lots_requested": base_lots,
            "drift_multiplier": _global_drift_risk_mult,
            "macro_multiplier": macro_mult,
            "combined_multiplier": round(combined_mult, 3),
            "final_lots": final_lots,
            "lot_size": macro_guard.config.lot_sizes.get(index, "unknown"),
            "total_units": final_lots * macro_guard.config.lot_sizes.get(index, 1),
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ══════════════════════════════════════════════════════════════
# DRIFT DETECTION ENDPOINTS
# ══════════════════════════════════════════════════════════════

@app.get("/drift")
def drift_dashboard():
    """
    Full drift detection dashboard.

    Shows drift status across all subsystems:
      - A2C reward stream (CoreNexus)
      - Signal accuracy (CoreNexus)
      - GARCH forecast error (VolatilityEngine)
      - VRP edge stability (VolatilityEngine)
      - Portfolio-level streams (P&L, slippage)
    """
    try:
        report = {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
            "engine": "ADWIN Drift Detection v2.0",
            "global_risk_multiplier": _global_drift_risk_mult,
            "system_tick": _system_tick,

            # ── A2C / Signal Engine drift ──
            "core_nexus": {
                "reward_stream": {
                    "mean": round(nexus._reward_adwin.mean, 6),
                    "std": round(nexus._reward_adwin.std, 6),
                    "window_size": nexus._reward_adwin.window_size,
                    "drift_count": nexus._reward_adwin.drift_count,
                    "last_drift": nexus._reward_adwin.detected_drift(),
                },
                "accuracy_stream": {
                    "mean": round(nexus._accuracy_adwin.mean, 4),
                    "std": round(nexus._accuracy_adwin.std, 4),
                    "window_size": nexus._accuracy_adwin.window_size,
                    "drift_count": nexus._accuracy_adwin.drift_count,
                    "last_drift": nexus._accuracy_adwin.detected_drift(),
                },
                "retrain_count": nexus._retrain_count,
            },

            # ── Volatility engine drift ──
            "volatility": {
                "garch_error": {
                    "mean": round(drift_vol._garch_adwin.mean, 6),
                    "std": round(drift_vol._garch_adwin.std, 6),
                    "window_size": drift_vol._garch_adwin.window_size,
                    "drift_count": drift_vol._garch_adwin.drift_count,
                    "refit_count": drift_vol._refit_count,
                },
                "vrp_edge": {
                    "mean": round(drift_vol._vrp_adwin.mean, 6),
                    "std": round(drift_vol._vrp_adwin.std, 6),
                    "window_size": drift_vol._vrp_adwin.window_size,
                    "drift_count": drift_vol._vrp_adwin.drift_count,
                },
            },

            # ── AetherNEXUS internal drift (if integrated) ──
            "aether_nexus": _get_nexus_drift_status(),

            # ── Portfolio-level streams ──
            "portfolio_streams": drift_monitor.report(),

            # ── Dispatcher action log ──
            "recent_actions": drift_dispatcher.get_action_log(10),
        }
        return report

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/drift/{stream}")
def drift_stream_detail(stream: str):
    """Get detailed drift info for a specific stream."""
    try:
        adwin_map = {
            "reward": nexus._reward_adwin,
            "accuracy": nexus._accuracy_adwin,
            "garch_error": drift_vol._garch_adwin,
            "vrp_edge": drift_vol._vrp_adwin,
        }

        for name in ["portfolio_pnl", "execution_slippage"]:
            adwin_inst = drift_monitor.get_adwin(name)
            if adwin_inst:
                adwin_map[name] = adwin_inst

        if stream not in adwin_map:
            return JSONResponse(
                {"error": f"Unknown stream: {stream}", "available": list(adwin_map.keys())},
                status_code=404,
            )

        adwin = adwin_map[stream]
        return {
            "stream": stream,
            "mean": round(adwin.mean, 6),
            "std": round(adwin.std, 6),
            "variance": round(adwin.variance, 8),
            "window_size": adwin.window_size,
            "total_updates": adwin.total_updates,
            "drift_count": adwin.drift_count,
            "last_drift": adwin.detected_drift(),
            "drift_history": adwin.get_drift_history(20),
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/drift/recover")
async def drift_recover():
    """Manually recover global risk multiplier after drifts resolve."""
    global _global_drift_risk_mult
    old = _global_drift_risk_mult
    _recover_risk()
    return {
        "old_multiplier": round(old, 3),
        "new_multiplier": round(_global_drift_risk_mult, 3),
        "status": "recovered" if _global_drift_risk_mult > old else "already_at_max",
    }


@app.post("/drift/reset/{stream}")
async def drift_reset_stream(stream: str):
    """Reset a drift monitor stream (after manual model retrain)."""
    try:
        adwin_map = {
            "reward": nexus._reward_adwin,
            "accuracy": nexus._accuracy_adwin,
            "garch_error": drift_vol._garch_adwin,
            "vrp_edge": drift_vol._vrp_adwin,
        }

        if stream in adwin_map:
            adwin_map[stream].reset()
            return {"status": "reset", "stream": stream}
        elif stream == "all":
            for adwin in adwin_map.values():
                adwin.reset()
            drift_monitor.reset_all()
            return {"status": "all_streams_reset"}
        else:
            return JSONResponse(
                {"error": f"Unknown stream: {stream}", "available": list(adwin_map.keys()) + ["all"]},
                status_code=404,
            )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ── Helper: extract drift status from AetherNEXUS internals ─

def _get_nexus_drift_status() -> dict:
    """Pull drift status from AetherNEXUS if it has drift-aware sub-engines."""
    status = {"integrated": False}
    try:
        if hasattr(nexus_v4, 'drift_vol'):
            status["integrated"] = True
            status["garch_drift_count"] = nexus_v4.drift_vol._garch_adwin.drift_count
            status["garch_refit_count"] = nexus_v4.drift_vol._refit_count
        if hasattr(nexus_v4, 'drift_regime'):
            status["regime_drift_count"] = nexus_v4.drift_regime._confidence_adwin.drift_count
            status["regime_retrain_count"] = nexus_v4.drift_regime._retrain_count
    except Exception:
        pass
    return status


# ══════════════════════════════════════════════════════════════
# TRADE OUTCOME RECORDING (feeds drift monitors)
# ══════════════════════════════════════════════════════════════

@app.post("/record-outcome")
async def record_outcome(symbol: str, pnl: float, slippage_bps: float = 0):
    """
    Record a trade outcome. Feeds:
      - A2C reward stream (CoreNexus drift monitor)
      - Portfolio P&L stream (central drift monitor)
      - Execution slippage stream (central drift monitor)
      - AetherNEXUS trade history
    """
    global _system_tick
    _system_tick += 1

    try:
        nexus.record_outcome(symbol, pnl)

        drift_monitor.update("portfolio_pnl", pnl)
        if slippage_bps > 0:
            drift_monitor.update("execution_slippage", slippage_bps)

        nexus_v4.record_outcome(pnl, {"symbol": symbol, "slippage_bps": slippage_bps})

        report = drift_monitor.report()
        actions = drift_dispatcher.dispatch(report, current_tick=_system_tick)

        return {
            "status": "recorded",
            "symbol": symbol,
            "pnl": pnl,
            "drift_actions_fired": actions,
            "global_risk_multiplier": _global_drift_risk_mult,
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ══════════════════════════════════════════════════════════════
# VOLATILITY ANALYSIS (drift-aware)
# ══════════════════════════════════════════════════════════════

@app.get("/volatility")
def volatility_analysis(index: str = "NIFTY"):
    """Drift-aware volatility analysis with auto GARCH refit."""
    try:
        prices = data.get_prices("^NSEI" if index == "NIFTY" else "^NSEBANK", period="1y")
        if len(prices) == 0:
            return {"error": "No price data"}

        result = drift_vol.full_analysis(
            spot=prices[-1],
            prices_history=prices,
            atm_ce_iv=15.0,
            atm_pe_iv=15.0,
        )
        return {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
            "engine": "VolatilityEngine + ADWIN drift monitoring",
            "index": index,
            "analysis": result,
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ══════════════════════════════════════════════════════════════
# EXISTING ENDPOINTS (unchanged)
# ══════════════════════════════════════════════════════════════

@app.get("/quant-features")
def quant_features():
    """Extract 73-model quant features for NIFTY."""
    try:
        prices = data.get_prices("^NSEI", period="2y")
        if len(prices) == 0:
            return {"error": "No price data"}

        df = data.fetch("^NSEI", period="2y")
        volumes = df["Volume"].values if "Volume" in df.columns else None

        features = quant.extract_all(prices, volumes)
        return {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
            "symbol": "NIFTY",
            "features": features,
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/ecs-crypto")
def ecs_crypto_signals():
    """ECS Crypto — Deribit GEX + Skew signals."""
    try:
        btc = ecs_crypto.generate_signal("BTC")
        eth = ecs_crypto.generate_signal("ETH")
        return {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M UTC"),
            "btc": btc,
            "eth": eth,
            "engine": "Expected Convexity Skew (ECS)",
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/risk")
def risk_dashboard():
    """Portfolio risk summary."""
    # Get most conservative macro multiplier across all cached sectors
    macro_mults = [c["multiplier"] for c in _macro_cache.values() if c.get("multiplier")]
    worst_macro = min(macro_mults) if macro_mults else 1.0

    return {
        "portfolio": risk.portfolio_summary(),
        "spot_trader": spot_trader.summary(),
        "options_trader": options_trader.summary(),
        "drift_risk_multiplier": _global_drift_risk_mult,
        "macro_risk_multiplier": worst_macro,
        "macro_per_sector": {s: round(c["multiplier"], 3) for s, c in _macro_cache.items()},
        "combined_risk_multiplier": round(
            _combined_risk_mult(_global_drift_risk_mult, worst_macro), 3
        ),
    }


@app.get("/backtest")
def run_backtest():
    """Run a quick NIFTY backtest and return results."""
    try:
        df = data.fetch("^NSEI", period="2y")
        if df.empty:
            return {"error": "No data for backtest"}

        spot_bt = SpotBacktester(capital=1_000_000, bull_threshold=60, bear_threshold=40)
        spot_result = spot_bt.run(df, "NIFTY", lookback=100)

        opt_bt = OptionsBacktester(capital=500_000, bull_threshold=60, bear_threshold=40)
        opt_result = opt_bt.run(df, "NIFTY", lookback=100)

        return {
            "date": datetime.now().strftime("%Y-%m-%d %H:%M IST"),
            "spot_backtest": {
                "total_return": spot_result.total_return_pct,
                "sharpe": spot_result.sharpe_ratio,
                "max_drawdown": spot_result.max_drawdown_pct,
                "trades": spot_result.total_trades,
                "win_rate": spot_result.win_rate_pct,
                "profit_factor": spot_result.profit_factor,
                "final_capital": spot_result.capital,
            },
            "options_backtest": {
                "total_return": opt_result.total_return_pct,
                "sharpe": opt_result.sharpe_ratio,
                "max_drawdown": opt_result.max_drawdown_pct,
                "trades": opt_result.total_trades,
                "win_rate": opt_result.win_rate_pct,
                "profit_factor": opt_result.profit_factor,
                "final_capital": opt_result.capital,
            },
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# ══════════════════════════════════════════════════════════════
# HEALTH CHECK (includes drift + macro status)
# ══════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    any_drift = (
        nexus._reward_adwin.detected_drift() or
        nexus._accuracy_adwin.detected_drift() or
        drift_vol._garch_adwin.detected_drift() or
        drift_vol._vrp_adwin.detected_drift() or
        drift_monitor.any_drift()
    )

    macro_mults = [c["multiplier"] for c in _macro_cache.values() if c.get("multiplier")]
    worst_macro = min(macro_mults) if macro_mults else 1.0
    macro_active = worst_macro < 1.0

    return {
        "status": "ok",
        "engines": {
            "core_nexus": "v3.0 (A2C + ADWIN drift)",
            "aether": "v3.1 (Adaptive)",
            "aether_nexus": "v4.0 (Kelly + Regime + Greeks + Tail Risk + Drift)",
            "quant_engine": "73 models",
            "ecs_crypto": "GEX+Skew",
            "backtester": "Spot+Options",
            "drift_detector": "ADWIN v2.0",
            "macro_guard": f"v{MacroGuard.VERSION} (Dynamic Sector-Aware Global Risk)",
        },
        "drift": {
            "any_active_drift": any_drift,
            "global_risk_multiplier": _global_drift_risk_mult,
            "total_drift_events": (
                nexus._reward_adwin.drift_count +
                nexus._accuracy_adwin.drift_count +
                drift_vol._garch_adwin.drift_count +
                drift_vol._vrp_adwin.drift_count
            ),
            "garch_refits": drift_vol._refit_count,
            "a2c_retrains": nexus._retrain_count,
        },
        "macro": {
            "macro_guard_active": macro_active,
            "worst_macro_multiplier": worst_macro,
            "per_sector": {s: round(c["multiplier"], 3) for s, c in _macro_cache.items()},
            "combined_multiplier": round(
                _combined_risk_mult(_global_drift_risk_mult, worst_macro), 3
            ),
        },
        "risk_controls_v23": {
            "dd_recovery": dd_recovery.summary(),
            "sector_limiter": "active",
            "position_rampup": position_rampup.summary(),
        },
        "system_tick": _system_tick,
        "timestamp": datetime.now().isoformat(),
    }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAPER TRADING (v3.1) — 30-Day Live Validation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@app.get("/paper/status")
async def paper_status():
    """Full paper trading dashboard — positions, P&L, metrics."""
    pt = get_paper_trader()
    return pt.status()


@app.post("/paper/start")
async def paper_start():
    """Start paper trading session."""
    pt = get_paper_trader()
    return pt.start()


@app.post("/paper/stop")
async def paper_stop():
    """Pause paper trading (state is preserved)."""
    pt = get_paper_trader()
    return pt.stop()


@app.post("/paper/scan")
async def paper_scan():
    """
    Trigger a manual scan — same as automatic 09:30 IST scan.
    Checks exits on open positions, generates new signals, enters trades.
    """
    pt = get_paper_trader()
    return pt.daily_scan()


@app.get("/paper/trades")
async def paper_trades():
    """Return all closed paper trades."""
    pt = get_paper_trader()
    trades = pt.trades_history()
    status = pt.status()
    return {
        "total_trades": len(trades),
        "win_rate": status["performance"]["win_rate"],
        "profit_factor": status["performance"]["profit_factor"],
        "trades": trades,
    }


@app.post("/paper/summary")
async def paper_summary():
    """Send daily summary to Telegram and return it."""
    pt = get_paper_trader()
    return pt.send_daily_summary()


@app.post("/paper/reset")
async def paper_reset(confirm: str = ""):
    """Reset paper trading — clears all state. Pass ?confirm=yes to execute."""
    if confirm != "yes":
        return {
            "status": "CONFIRM_REQUIRED",
            "message": "This will delete all paper trading data. Call with ?confirm=yes",
        }

    import shutil
    from paper_trader import PAPER_DIR

    if PAPER_DIR.exists():
        shutil.rmtree(PAPER_DIR)

    return {"status": "RESET", "message": "Paper trading data cleared. POST /paper/start to begin fresh."}


# ── Entry Point ──────────────────────────────────────────────

def start_server():
    """CLI entrypoint for mime-server."""
    import uvicorn
    start_scheduler()  # Start paper trading scheduler (09:30 / 15:20 / 15:45 IST)
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    start_server()
