"""
╔══════════════════════════════════════════════════════════════════════╗
║  AetherNEXUS v5.0 — Research-Grade Institutional Orchestrator      ║
║  12-Gate Pipeline with Independent Data Path                        ║
║                                                                     ║
║  v5.0 — Complete Rebuild:                                          ║
║    ✓ Independent data path (works without NSE API)                 ║
║    ✓ Never exits early on base HOLD — runs all intelligence gates  ║
║    ✓ Bayesian Kelly with informed priors (no cold-start block)     ║
║    ✓ DTE-adaptive theta/gamma gate (doesn't block weekly trades)   ║
║    ✓ Full stock F&O support via AetherTrader v4.0                  ║
║    ✓ ADWIN drift detection with JSON persistence                   ║
║    ✓ Regime-conditional strategy selection                         ║
║    ✓ Portfolio-level Greeks aggregation + margin tracking           ║
║    ✓ Multi-asset: indices + 154 F&O stocks + futures               ║
║                                                                     ║
║  Gate Architecture:                                                 ║
║    1. Data Acquisition (yfinance — never fails)                    ║
║    2. Macro Score (z-score continuous — no hardcoded thresholds)   ║
║    3. Regime Detection (HMM + DFA Hurst)                           ║
║    4. Volatility Analysis (GARCH + VRP + Vol Cone)                 ║
║    5. IV Surface (rank, percentile, term structure)                ║
║    6. Tail Risk Shield (CVaR, hedge recommendation)                ║
║    7. Strategy Generation (multi-leg, regime-conditional)          ║
║    8. Greeks Filter (DTE-adaptive theta/gamma)                     ║
║    9. Kelly Sizing (Bayesian — informed priors, no cold-start)     ║
║   10. Margin Check (SPAN-scenario, utilization limits)             ║
║   11. Drift Gate (ADWIN on GARCH/VRP/regime — persisted)          ║
║   12. Portfolio Risk (aggregate Greeks, correlation, alerts)       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

# ── v4.0 Options Engine (new, BSM-native) ──
from aether_options_model import (
    AetherOptionsTrader, BSMEngine, IVSurface, StrategyEngine,
    PortfolioGreeks, MarginEstimator, MacroScorer, Strategy,
    FNO_LOT_SIZE, LiquidityGate, _strike_step,
)

# Optional: Event calendar
try:
    from event_calendar import EventCalendar, DividendAnalyzer
    HAS_EVENTS = True
except ImportError:
    HAS_EVENTS = False

# ── Existing intelligence modules from models/ ──
try:
    from models.volatility_engine import VolatilityEngine, VarianceRiskPremium
    HAS_VOL_ENGINE = True
except ImportError:
    HAS_VOL_ENGINE = False
    print("  ⚠️ volatility_engine not found — using built-in IV surface")

try:
    from models.regime_detector import RegimeDetector
    HAS_REGIME = True
except ImportError:
    HAS_REGIME = False
    print("  ⚠️ regime_detector not found — using fallback")

try:
    from models.greeks_engine import GreeksCalculator
    HAS_GREEKS = True
except ImportError:
    HAS_GREEKS = False

try:
    from models.kelly_sizing import KellyCriterion
    HAS_KELLY = True
except ImportError:
    HAS_KELLY = False

try:
    from models.tail_risk import TailRiskShield
    HAS_TAIL = True
except ImportError:
    HAS_TAIL = False

# ── Drift detection ──
try:
    from drift_detector import ADWIN, DriftMonitor
    HAS_DRIFT = True
except ImportError:
    HAS_DRIFT = False
    print("  ⚠️ drift_detector not found — drift gate disabled")

# ── Config (with fallbacks) ──
try:
    from config import RISK_FREE_RATE, INITIAL_CAPITAL, MAX_RISK_PER_TRADE
except ImportError:
    RISK_FREE_RATE = 0.07
    INITIAL_CAPITAL = 200_000
    MAX_RISK_PER_TRADE = 0.02


# ═══════════════════════════════════════════════════════════════
#  BAYESIAN KELLY — Informed Priors (Solves Cold-Start)
# ═══════════════════════════════════════════════════════════════

class BayesianKelly:
    """
    Kelly criterion with Bayesian updating.
    
    OLD problem: Empty trade history → 50% win rate → Kelly = 0 → blocks all trades.
    
    NEW approach: Use literature-based priors for each strategy type,
    then update with actual trade outcomes via conjugate Beta-Binomial.
    
    Strategy priors from academic literature:
    - Naked option selling: ~68% win rate, avg win/loss ratio 0.35
    - Iron condors: ~72% win rate, avg win/loss ratio 0.25
    - Vertical spreads: ~45% win rate, avg win/loss ratio 1.5
    - Directional long: ~40% win rate, avg win/loss ratio 2.0
    - Straddle/strangle buy: ~35% win rate, avg win/loss ratio 2.5
    """

    # Prior parameters: (alpha, beta) for Beta distribution
    # alpha = prior wins, beta = prior losses (pseudocounts)
    PRIORS = {
        'neutral_sell':     {'alpha': 17, 'beta': 8,  'avg_win_loss_ratio': 0.35},
        'spread':           {'alpha': 9,  'beta': 11, 'avg_win_loss_ratio': 1.5},
        'directional_long': {'alpha': 8,  'beta': 12, 'avg_win_loss_ratio': 2.0},
        'vol_long':         {'alpha': 7,  'beta': 13, 'avg_win_loss_ratio': 2.5},
        'futures':          {'alpha': 10, 'beta': 10, 'avg_win_loss_ratio': 1.0},
    }
    DEFAULT_PRIOR = {'alpha': 10, 'beta': 10, 'avg_win_loss_ratio': 1.0}

    def __init__(self, fraction: float = 0.5, max_fraction: float = 0.25):
        """
        fraction: Kelly scaling (0.5 = half-Kelly, standard for real trading)
        max_fraction: hard cap on Kelly fraction to prevent blow-ups
        """
        self.fraction = fraction
        self.max_fraction = max_fraction
        self.trade_history: Dict[str, List[float]] = {}

    def record_trade(self, strategy_type: str, pnl: float):
        """Record a completed trade outcome."""
        if strategy_type not in self.trade_history:
            self.trade_history[strategy_type] = []
        self.trade_history[strategy_type].append(pnl)

    def get_posterior(self, strategy_type: str) -> dict:
        """
        Compute posterior win rate using Beta-Binomial conjugate update.
        
        posterior_win_rate = (alpha + wins) / (alpha + beta + total_trades)
        """
        prior = self.PRIORS.get(strategy_type, self.DEFAULT_PRIOR)
        alpha = prior['alpha']
        beta = prior['beta']
        wl_ratio = prior['avg_win_loss_ratio']

        trades = self.trade_history.get(strategy_type, [])
        if trades:
            wins = sum(1 for t in trades if t > 0)
            losses = len(trades) - wins
            alpha += wins
            beta += losses

            # Update win/loss ratio from actual data
            win_pnls = [t for t in trades if t > 0]
            loss_pnls = [abs(t) for t in trades if t < 0]
            if win_pnls and loss_pnls:
                wl_ratio = np.mean(win_pnls) / np.mean(loss_pnls)

        posterior_wr = alpha / (alpha + beta)

        return {
            'win_rate': round(posterior_wr, 3),
            'alpha': alpha,
            'beta': beta,
            'n_trades': len(trades),
            'win_loss_ratio': round(wl_ratio, 2),
            'strategy_type': strategy_type,
        }

    def optimal_lots(
        self,
        strategy_type: str,
        account_size: float,
        avg_premium: float,
        lot_size: int,
        margin_per_lot: float,
        regime_multiplier: float = 1.0,
    ) -> dict:
        """
        Compute optimal lot count using Bayesian Kelly.
        
        Kelly formula: f* = (p * b - q) / b
        where p = win rate, q = 1 - p, b = avg_win / avg_loss
        """
        post = self.get_posterior(strategy_type)
        p = post['win_rate']
        b = post['win_loss_ratio']
        q = 1 - p

        # Kelly fraction
        raw_kelly = (p * b - q) / b if b > 0 else 0
        raw_kelly = max(0, raw_kelly)

        # Apply scaling and cap
        scaled = raw_kelly * self.fraction * regime_multiplier
        capped = min(scaled, self.max_fraction)

        # Convert to lots
        risk_capital = account_size * capped
        risk_per_lot = avg_premium * lot_size * 2  # 2x premium as risk estimate
        lots_by_risk = int(risk_capital / max(risk_per_lot, 1))
        lots_by_margin = int(account_size * 0.5 / max(margin_per_lot, 1))

        final_lots = max(1, min(lots_by_risk, lots_by_margin))

        return {
            'lots': final_lots,
            'qty': final_lots * lot_size,
            'kelly_raw': round(raw_kelly, 4),
            'kelly_scaled': round(scaled, 4),
            'kelly_capped': round(capped, 4),
            'posterior': post,
            'regime_mult': regime_multiplier,
        }


# ═══════════════════════════════════════════════════════════════
#  DRIFT STATE PERSISTENCE
# ═══════════════════════════════════════════════════════════════

class DriftPersistence:
    """Save/load ADWIN drift monitor state between runs."""

    DEFAULT_PATH = 'daily_output/drift_state.json'

    @staticmethod
    def save(drift_report: dict, path: str = None):
        path = path or DriftPersistence.DEFAULT_PATH
        os.makedirs(os.path.dirname(path), exist_ok=True)
        drift_report['saved_at'] = datetime.now().isoformat()
        with open(path, 'w') as f:
            json.dump(drift_report, f, indent=2, default=str)

    @staticmethod
    def load(path: str = None) -> dict:
        path = path or DriftPersistence.DEFAULT_PATH
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except Exception:
                pass
        return {}


# ═══════════════════════════════════════════════════════════════
#  AetherNEXUS v5.0 — Main Orchestrator
# ═══════════════════════════════════════════════════════════════

class AetherNEXUS:
    """
    12-gate institutional orchestrator.
    
    Key v5.0 improvements over v4.1:
    1. Independent data path — never depends on NSE API
    2. Never exits early on HOLD — runs ALL intelligence gates
    3. Bayesian Kelly — informed priors, no cold-start blocking
    4. DTE-adaptive Greeks filter — doesn't block weekly trades
    5. Stock F&O via AetherTrader v4.0 (154 stocks)
    6. Persisted drift state between runs
    7. Regime-conditional strategy map
    """

    VERSION = "5.0-NEXUS"

    # Regime → allowed strategy types
    REGIME_STRATEGY_MAP = {
        'CRISIS':         ['spread', 'directional_long'],  # Only defined-risk
        'HIGH_VOL_RANGE': ['neutral_sell', 'spread'],       # Short premium + defined risk
        'HIGH_VOL_TREND': ['spread', 'futures'],             # Directional defined risk
        'LOW_VOL_TREND':  ['directional_long', 'spread', 'neutral_sell', 'futures'],
        'LOW_VOL_RANGE':  ['neutral_sell', 'vol_long'],      # Sell premium or buy cheap vol
        'MEAN_REVERSION': ['neutral_sell', 'spread'],
        'UNKNOWN':        ['spread'],                         # Conservative default
    }

    def __init__(self, account_size: float = None):
        self.account_size = account_size or INITIAL_CAPITAL

        # v4.0 Options Engine (BSM-native, no NSE dependency)
        self.options = AetherOptionsTrader(self.account_size, RISK_FREE_RATE)
        self.bsm = BSMEngine()
        self.iv_surface = IVSurface()
        self.macro_scorer = MacroScorer()
        self.portfolio = PortfolioGreeks()
        self.margin_est = MarginEstimator()

        # Intelligence modules (with graceful fallbacks)
        self.vol_engine = VolatilityEngine(risk_free_rate=RISK_FREE_RATE) if HAS_VOL_ENGINE else None
        self.regime_detector = RegimeDetector(n_components=3) if HAS_REGIME else None
        self.greeks_calc = GreeksCalculator(risk_free_rate=RISK_FREE_RATE) if HAS_GREEKS else None
        self.tail_risk = TailRiskShield(confidence=0.95) if HAS_TAIL else None

        # Bayesian Kelly (replaces broken frequentist Kelly)
        self.kelly = BayesianKelly(fraction=0.5, max_fraction=0.25)

        # Drift monitors
        if HAS_DRIFT:
            self.drift_monitor = DriftMonitor(
                streams=['garch_error', 'vrp', 'regime_conf', 'tail_cvar'],
                custom_streams={
                    'garch_error':  {'delta': 0.002, 'min_window': 30},
                    'vrp':          {'delta': 0.003, 'min_window': 25},
                    'regime_conf':  {'delta': 0.002, 'min_window': 30},
                    'tail_cvar':    {'delta': 0.005, 'min_window': 20},
                }
            )
        else:
            self.drift_monitor = None

        # State
        self.price_history: Dict[str, np.ndarray] = {}
        self._regime_fitted: Dict[str, bool] = {}
        self._garch_refit_count = 0
        self._regime_retrain_count = 0
        self._drift_blocked_count = 0
        self.margin_used = 0.0

        # Load persisted drift state
        self._load_drift_state()

        print(f"✅ AetherNEXUS {self.VERSION} initialized")
        print(f"   Account: Rs {self.account_size:,.0f}")

        # Intelligence level: tracks how many modules are active
        # Full intelligence = 6 modules, each worth ~16%
        self.intelligence_modules = {
            'volatility_engine': HAS_VOL_ENGINE,
            'regime_detector': HAS_REGIME,
            'greeks_engine': HAS_GREEKS,
            'tail_risk': HAS_TAIL,
            'drift_monitor': HAS_DRIFT,
            'bayesian_kelly': True,  # Always available (built-in)
        }
        active = sum(v for v in self.intelligence_modules.values())
        total = len(self.intelligence_modules)
        self.intelligence_level = round(active / total * 100)
        # Confidence discount: fewer modules = lower max confidence in signals
        self.confidence_cap = min(100, 40 + self.intelligence_level * 0.6)
        # → Full modules (100%): cap = 100
        # → Only BSM+Kelly (33%): cap = 60 (can never score above 60)
        # → All missing (17%): cap = 50 (pure macro only)

        print(f"   Modules: Vol={'✓' if HAS_VOL_ENGINE else '✗'} "
              f"Regime={'✓' if HAS_REGIME else '✗'} "
              f"Greeks={'✓' if HAS_GREEKS else '✗'} "
              f"Kelly=Bayesian "
              f"Tail={'✓' if HAS_TAIL else '✗'} "
              f"Drift={'✓' if HAS_DRIFT else '✗'}")
        print(f"   Intelligence: {self.intelligence_level}% ({active}/{total} modules) "
              f"→ confidence cap {self.confidence_cap:.0f}%")
        if self.intelligence_level < 60:
            print(f"   ⚠️ DEGRADED MODE: {total-active} modules missing — "
                  f"strategies capped at {self.confidence_cap:.0f} score")

    # ── Data Management ─────────────────────────────────────

    def set_price_history(self, key: str, prices: np.ndarray):
        """Load historical prices for regime/GARCH/tail analysis."""
        self.price_history[key] = np.array(prices, dtype=float)
        if HAS_REGIME and self.regime_detector and len(prices) >= 60:
            try:
                self.regime_detector.fit(prices)
                self._regime_fitted[key] = True
            except Exception as e:
                print(f"  ⚠️ Regime fit failed for {key}: {e}")

    def set_flows(self, fii: float, dii: float):
        self.options.set_flows(fii, dii)

    # ── Backward-Compatible Interface (for daily_signals_v3.py) ──

    def generate_signal(self, index_or_data='NIFTY', *args, **kwargs):
        """
        Backward-compatible interface.
        
        Called as generate_signal("NIFTY"):
            → Per-index signal (old v4.1 interface for daily_signals_v3.py)
            → Returns: {signal, spot, reason, v4_modules, chain_snapshot, ...}
        
        Called as generate_signal(stock_data={...}, equity_signals=[...], vix=15):
            → Full F&O universe scan (new v5.0 interface)
            → Returns: {strategies, portfolio_greeks, gates, ...}
        """
        # Detect old vs new call pattern
        if isinstance(index_or_data, str) and 'stock_data' not in kwargs:
            return self._generate_index_signal(index_or_data)
        elif isinstance(index_or_data, str) and 'stock_data' in kwargs:
            # Called as generate_signal(stock_data=..., vix=...) — kwargs-only new interface
            return self.generate_full_signal(**kwargs)
        else:
            # Called as generate_signal({stock_data_dict}, ...) — positional new interface
            return self.generate_full_signal(index_or_data, *args, **kwargs)

    def _generate_index_signal(self, index: str = 'NIFTY') -> dict:
        """
        Per-index signal compatible with daily_signals_v3.py Aether pipeline.
        
        Returns the old-format dict:
        {signal, spot, reason, chain_snapshot, v4_modules, gates_passed, position, trade}
        """
        import yfinance as yf

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M IST")
        result = {
            'signal': 'HOLD',
            'reason': '',
            'spot': 0,
            'version': self.VERSION,
            'timestamp': timestamp,
            'chain_snapshot': {},    # No NSE chain — BSM-only
            'v4_modules': {},
            'trade': {},
            'position': {},
            'gates_passed': 0,
        }

        try:
            # Get prices from stored history or fetch
            prices = self.price_history.get(index)
            if prices is None or len(prices) < 30:
                # Try to fetch
                yf_sym = '^NSEI' if index == 'NIFTY' else ('^NSEBANK' if index == 'BANKNIFTY' else '^NSEI')
                try:
                    df = yf.download(yf_sym, period='1y', progress=False)
                    if len(df) > 30:
                        prices = df['Close'].values.flatten().astype(float)
                        self.price_history[index] = prices
                except Exception:
                    pass

            if prices is None or len(prices) < 30:
                result['reason'] = f'Insufficient price data for {index}'
                return result

            spot = float(prices[-1])
            result['spot'] = round(spot, 1)

            # Get VIX
            vix_data = self.price_history.get('VIX')
            if vix_data is not None and len(vix_data) > 0:
                vix = float(vix_data[-1])
                vix_history = vix_data
            else:
                try:
                    vix_df = yf.download('^INDIAVIX', period='1y', progress=False)
                    if len(vix_df) > 0:
                        vix = float(vix_df['Close'].values.flatten()[-1])
                        vix_history = vix_df['Close'].values.flatten()
                        self.price_history['VIX'] = vix_history
                    else:
                        vix = 15.0
                        vix_history = np.array([15.0] * 30)
                except Exception:
                    vix = 15.0
                    vix_history = np.array([15.0] * 30)

            sigma = vix / 100
            gates_passed = 0

            # ── Gate 3: Regime Detection ──
            regime_result = {'regime': 'UNKNOWN', 'risk_multiplier': 1.0}
            if HAS_REGIME and self.regime_detector and len(prices) >= 60:
                try:
                    if not self._regime_fitted.get(index):
                        self.regime_detector.fit(prices)
                        self._regime_fitted[index] = True
                    regime_result = self.regime_detector.detect(prices)
                    gates_passed += 1
                except Exception as e:
                    regime_result['error'] = str(e)

                # Drift monitoring on regime confidence
                if self.drift_monitor:
                    conf = regime_result.get('combined_confidence',
                           regime_result.get('regime_stability', 50) / 100)
                    self.drift_monitor.update('regime_conf', conf)
                    if self.drift_monitor.check_drift('regime_conf'):
                        try:
                            self.regime_detector.fit(prices)
                            self._regime_retrain_count += 1
                            self.drift_monitor.reset_stream('regime_conf')
                            regime_result = self.regime_detector.detect(prices)
                            regime_result['auto_retrained'] = True
                        except Exception:
                            pass

            result['v4_modules']['regime'] = regime_result
            regime = regime_result.get('regime', 'UNKNOWN')

            # ── Gate 4: Volatility / VRP ──
            rv_20d = 0
            if len(prices) > 21:
                rv_20d = float(np.std(np.diff(np.log(prices[-22:]))) * np.sqrt(252) * 100)
            vrp = vix - rv_20d

            vol_result = {}
            if HAS_VOL_ENGINE and self.vol_engine and len(prices) >= 30:
                try:
                    vol_result = self.vol_engine.full_analysis(
                        spot=spot, prices_history=prices, atm_ce_iv=vix, atm_pe_iv=vix)
                    vrp_data = vol_result.get('variance_risk_premium', {})
                    vrp = vrp_data.get('vrp_conservative', vrp)
                    gates_passed += 1

                    if self.drift_monitor:
                        garch_f = vol_result.get('garch', {}).get('avg_forecast_vol', 0)
                        if garch_f > 0 and rv_20d > 0:
                            self.drift_monitor.update('garch_error', abs(rv_20d - garch_f))
                            if self.drift_monitor.check_drift('garch_error'):
                                recent = prices[-120:] if len(prices) >= 120 else prices
                                self.vol_engine.garch.fit_from_prices(recent)
                                self._garch_refit_count += 1
                                self.drift_monitor.reset_stream('garch_error')
                except Exception:
                    pass

            result['v4_modules']['volatility'] = {
                'vix': vix, 'rv_20d': round(rv_20d, 1), 'vrp': round(vrp, 1),
                **vol_result,
            }

            # ── Gate 5: IV Surface ──
            iv_rank = 50.0
            if len(vix_history) > 30:
                ivr = self.iv_surface.iv_rank(vix, vix_history)
                iv_rank = ivr['iv_rank']
            result['v4_modules']['iv'] = {'iv_rank': iv_rank}
            gates_passed += 1

            # ── Gate 6: Tail Risk ──
            tail_result = {'risk_level': 'NORMAL', 'cvar_95': 0}
            if HAS_TAIL and self.tail_risk and len(prices) >= 30:
                try:
                    returns = np.diff(np.log(prices))
                    cvar_data = self.tail_risk.compute_cvar(returns)
                    cvar = cvar_data.get('cvar', -0.02)
                    tail_result = {
                        'cvar_95': cvar,
                        'risk_level': 'CRITICAL' if cvar < -0.05 else (
                                      'ELEVATED' if cvar < -0.03 else 'NORMAL'),
                    }
                    gates_passed += 1
                except Exception:
                    pass
            result['v4_modules']['tail_risk'] = tail_result

            # ── Gate 11: Drift ──
            drift_status = self._evaluate_drift()
            result['v4_modules']['drift'] = drift_status
            if drift_status['action'] == 'PASS':
                gates_passed += 1

            # ── Macro Score ──
            mom = (prices[-1] - prices[-21]) / prices[-21] if len(prices) > 21 else 0
            macro = self.macro_scorer.compute_score(
                vix=vix, vix_history=vix_history, rv_20d=rv_20d,
                momentum_nifty=mom, fii_net=self.options.fii_flow,
                dii_net=self.options.dii_flow)
            result['v4_modules']['macro'] = macro
            gates_passed += 1

            # ── Generate Index Signal ──
            # Use macro bias + regime + VRP for directional call
            lot_size = FNO_LOT_SIZE.get(index, 25)
            step = _strike_step(spot)
            atm = round(spot / step) * step

            if tail_result['risk_level'] == 'CRITICAL':
                result['signal'] = 'HOLD'
                result['reason'] = f"CRITICAL tail risk (CVaR {tail_result['cvar_95']:.2%})"
            elif drift_status['action'] == 'BLOCK':
                result['signal'] = 'HOLD'
                result['reason'] = f"Drift blocked: {drift_status.get('reason', '')}"
            elif regime == 'CRISIS':
                result['signal'] = 'HOLD'
                result['reason'] = 'CRISIS regime — naked selling blocked'
            elif macro['bias'] == 'BULLISH' and vrp > 0:
                result['signal'] = 'SELL_PE'
                result['reason'] = f"Bullish macro ({macro['score']:.0f}), VRP +{vrp:.1f}"
                pe_k = BSMEngine.delta_strike(spot, 25/365, self.r, sigma, -0.15, 'PE')
                pe_g = BSMEngine.greeks(spot, pe_k, 25/365, self.r, sigma, 'PE')
                result['trade'] = {
                    'option_type': 'PE', 'strike': pe_k,
                    'premium': pe_g['price'], 'delta': pe_g['delta'],
                    'theta': pe_g['theta'], 'action': 'SELL',
                }
                kelly = self.kelly.optimal_lots(
                    'neutral_sell', self.account_size, pe_g['price'], lot_size,
                    spot * lot_size * 0.15)
                result['position'] = {'lots': kelly['lots'], 'qty': kelly['lots'] * lot_size}
                gates_passed += 1
            elif macro['bias'] == 'BEARISH' and vrp > 0:
                result['signal'] = 'SELL_CE'
                result['reason'] = f"Bearish macro ({macro['score']:.0f}), VRP +{vrp:.1f}"
                ce_k = BSMEngine.delta_strike(spot, 25/365, self.r, sigma, 0.15, 'CE')
                ce_g = BSMEngine.greeks(spot, ce_k, 25/365, self.r, sigma, 'CE')
                result['trade'] = {
                    'option_type': 'CE', 'strike': ce_k,
                    'premium': ce_g['price'], 'delta': ce_g['delta'],
                    'theta': ce_g['theta'], 'action': 'SELL',
                }
                kelly = self.kelly.optimal_lots(
                    'neutral_sell', self.account_size, ce_g['price'], lot_size,
                    spot * lot_size * 0.15)
                result['position'] = {'lots': kelly['lots'], 'qty': kelly['lots'] * lot_size}
                gates_passed += 1
            else:
                result['signal'] = 'HOLD'
                result['reason'] = f"Neutral macro ({macro['score']:.0f}), no edge"

            result['gates_passed'] = gates_passed

            # Save drift state
            self._save_drift_state()

            return result

        except Exception as e:
            import traceback
            result['signal'] = 'HOLD'
            result['reason'] = f'Error: {e}'
            result['traceback'] = traceback.format_exc()
            return result

    # ── Full F&O Universe Scan (new v5.0 interface) ──────────

    def generate_full_signal(
        self,
        stock_data: Dict[str, 'pd.DataFrame'],
        equity_signals: List[dict],
        vix: float,
        vix_history: np.ndarray = None,
        nifty_prices: np.ndarray = None,
        nifty_momentum: float = 0.0,
    ) -> dict:
        """
        Full 12-gate pipeline.
        
        Unlike v4.1, this NEVER exits early on HOLD.
        All gates run and produce intelligence, even if final signal is HOLD.
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M IST")
        result = {
            'version': self.VERSION,
            'timestamp': timestamp,
            'gates': {},
            'gate_count': 0,
            'final_signal': 'HOLD',
            'strategies': [],
            'portfolio': {},
            'diagnostics': {},
        }

        try:
            sigma_market = vix / 100 if vix > 0 else 0.15
            prices = nifty_prices if nifty_prices is not None else None

            # ════════════════════════════════════════════
            # GATE 1: Data Acquisition
            # ════════════════════════════════════════════
            gate1 = {
                'name': 'Data Acquisition',
                'status': 'PASS',
                'stocks_loaded': len(stock_data),
                'equity_signals': len(equity_signals),
                'vix': vix,
                'has_nifty_history': prices is not None and len(prices) > 30,
            }
            result['gates']['G1_data'] = gate1

            if len(stock_data) == 0:
                gate1['status'] = 'WARN'
                gate1['reason'] = 'No stock data — run with yfinance fetch first'

            # ════════════════════════════════════════════
            # GATE 2: Macro Score (z-score, continuous)
            # ════════════════════════════════════════════
            vh = vix_history if vix_history is not None else np.array([vix] * 30)
            rv_20d = 0
            if prices is not None and len(prices) > 21:
                rv_20d = float(np.std(np.diff(np.log(prices[-22:]))) * np.sqrt(252) * 100)

            macro = self.macro_scorer.compute_score(
                vix=vix, vix_history=vh, rv_20d=rv_20d,
                momentum_nifty=nifty_momentum,
                fii_net=self.options.fii_flow,
                dii_net=self.options.dii_flow,
            )

            result['gates']['G2_macro'] = {
                'name': 'Macro Score',
                'status': 'PASS',
                'score': macro['score'],
                'bias': macro['bias'],
                'components': macro['components'],
            }

            # ════════════════════════════════════════════
            # GATE 3: Regime Detection
            # ════════════════════════════════════════════
            regime_result = {'regime': 'UNKNOWN', 'risk_multiplier': 1.0}
            if HAS_REGIME and self.regime_detector and prices is not None and len(prices) >= 60:
                try:
                    if not self._regime_fitted.get('nifty'):
                        self.regime_detector.fit(prices)
                        self._regime_fitted['nifty'] = True
                    regime_result = self.regime_detector.detect(prices)
                except Exception as e:
                    regime_result['error'] = str(e)

            regime = regime_result.get('regime', 'UNKNOWN')
            regime_mult = regime_result.get('risk_multiplier', 1.0)

            # Monitor regime confidence for drift
            if self.drift_monitor:
                conf = regime_result.get('combined_confidence',
                       regime_result.get('regime_stability', 50) / 100)
                self.drift_monitor.update('regime_conf', conf)

                # Auto-retrain if confidence is drifting low
                if (self.drift_monitor.check_drift('regime_conf') and
                    HAS_REGIME and self.regime_detector):
                    try:
                        self.regime_detector.fit(prices)
                        self._regime_retrain_count += 1
                        self.drift_monitor.reset_stream('regime_conf')
                        regime_result = self.regime_detector.detect(prices)
                        regime_result['auto_retrained'] = True
                        regime = regime_result.get('regime', 'UNKNOWN')
                    except Exception:
                        pass

            result['gates']['G3_regime'] = {
                'name': 'Regime Detection',
                'status': 'PASS' if regime != 'UNKNOWN' else 'WARN',
                'regime': regime,
                'risk_multiplier': regime_mult,
                'hurst': regime_result.get('dfa_hurst', regime_result.get('hurst', 0)),
                'confidence': regime_result.get('combined_confidence',
                              regime_result.get('confidence', 0)),
                'auto_retrained': regime_result.get('auto_retrained', False),
            }

            # ════════════════════════════════════════════
            # GATE 4: Volatility Analysis (GARCH + VRP)
            # ════════════════════════════════════════════
            vol_result = {}
            vrp_val = vix - rv_20d

            if HAS_VOL_ENGINE and self.vol_engine and prices is not None and len(prices) >= 30:
                try:
                    vol_result = self.vol_engine.full_analysis(
                        spot=float(prices[-1]),
                        prices_history=prices,
                        atm_ce_iv=vix, atm_pe_iv=vix,
                    )

                    # Monitor GARCH error for drift
                    garch_forecast = vol_result.get('garch', {}).get('avg_forecast_vol', 0)
                    if garch_forecast > 0 and rv_20d > 0 and self.drift_monitor:
                        garch_error = abs(rv_20d - garch_forecast)
                        self.drift_monitor.update('garch_error', garch_error)

                        # Auto-refit GARCH on drift
                        if self.drift_monitor.check_drift('garch_error'):
                            recent = prices[-120:] if len(prices) >= 120 else prices
                            self.vol_engine.garch.fit_from_prices(recent)
                            self._garch_refit_count += 1
                            self.drift_monitor.reset_stream('garch_error')
                            vol_result['garch_auto_refitted'] = True

                    # Update VRP from vol engine
                    vrp_data = vol_result.get('variance_risk_premium', {})
                    vrp_val = vrp_data.get('vrp_conservative', vrp_val)

                    if self.drift_monitor:
                        self.drift_monitor.update('vrp', vrp_val)

                except Exception as e:
                    vol_result = {'error': str(e)}

            # IV surface from historical data
            iv_data = {}
            if prices is not None and len(prices) >= 60:
                iv_data = {
                    'rv_multi': self.iv_surface.realized_vol_multi(prices),
                    'term_structure': self.iv_surface.vol_term_structure(prices),
                    'vol_cone': self.iv_surface.vol_cone(prices),
                }

            result['gates']['G4_volatility'] = {
                'name': 'Volatility Analysis',
                'status': 'PASS' if vol_result or iv_data else 'SKIP',
                'vix': vix,
                'rv_20d': round(rv_20d, 1),
                'vrp': round(vrp_val, 1),
                'garch_refitted': vol_result.get('garch_auto_refitted', False),
                'term_structure': iv_data.get('term_structure', {}).get('structure', 'UNKNOWN'),
                'vol_cone_20d': iv_data.get('vol_cone', {}).get('20d', {}).get('zone', 'UNKNOWN'),
            }

            # ════════════════════════════════════════════
            # GATE 5: IV Surface (rank, percentile)
            # ════════════════════════════════════════════
            iv_rank = 50.0
            if vix_history is not None and len(vix_history) > 30:
                ivr = self.iv_surface.iv_rank(vix, vix_history)
                iv_rank = ivr['iv_rank']
            
            result['gates']['G5_iv_surface'] = {
                'name': 'IV Surface',
                'status': 'PASS',
                'iv_rank': iv_rank,
                'signal': ('SELL_PREMIUM' if iv_rank > 60 else
                           'BUY_PREMIUM' if iv_rank < 30 else 'NEUTRAL'),
            }

            # ════════════════════════════════════════════
            # GATE 6: Tail Risk Shield
            # ════════════════════════════════════════════
            tail_result = {'risk_level': 'NORMAL', 'cvar_95': 0}
            if HAS_TAIL and self.tail_risk and prices is not None and len(prices) >= 30:
                try:
                    returns = np.diff(np.log(prices))
                    tail_calc = self.tail_risk.compute_cvar(returns)
                    cvar = tail_calc.get('cvar', -0.02)
                    risk_level = 'CRITICAL' if cvar < -0.05 else ('ELEVATED' if cvar < -0.03 else 'NORMAL')
                    tail_result = {
                        'var_95': tail_calc.get('var', 0),
                        'cvar_95': cvar,
                        'risk_level': risk_level,
                    }

                    if self.drift_monitor:
                        self.drift_monitor.update('tail_cvar', abs(cvar))

                except Exception as e:
                    tail_result['error'] = str(e)

            result['gates']['G6_tail_risk'] = {
                'name': 'Tail Risk Shield',
                'status': 'BLOCK' if tail_result['risk_level'] == 'CRITICAL' else 'PASS',
                **tail_result,
            }

            tail_block = tail_result['risk_level'] == 'CRITICAL'

            # ════════════════════════════════════════════
            # GATE 7: Strategy Generation (multi-strategy, regime-conditional)
            # ════════════════════════════════════════════
            scan_result = self.options.scan_fno_universe(
                stock_data=stock_data,
                equity_signals=equity_signals,
                vix=vix,
                vix_history=vix_history,
                nifty_momentum=nifty_momentum,
                regime=regime,
                vrp=vrp_val,
            )

            all_strategies = scan_result.get('top_strategies', [])

            # Apply intelligence-level confidence cap
            # Fewer active modules → lower max score (prevents overconfident trades in degraded mode)
            if self.intelligence_level < 100:
                for s in all_strategies:
                    s.score = min(s.score, self.confidence_cap)

            # Regime-conditional filtering
            allowed_types = self.REGIME_STRATEGY_MAP.get(regime, ['spread'])
            if tail_block:
                allowed_types = ['spread']  # Only defined-risk in critical tail

            regime_filtered = [s for s in all_strategies if s.strategy_type in allowed_types]
            if not regime_filtered and all_strategies:
                regime_filtered = all_strategies[:3]  # Fallback to top 3 if filter too strict

            result['gates']['G7_strategy'] = {
                'name': 'Strategy Generation + Liquidity Gate',
                'status': 'PASS' if regime_filtered else 'WARN',
                'generated': len(all_strategies),
                'regime_filtered': len(regime_filtered),
                'liq_rejected': scan_result.get('liq_rejected', 0),
                'allowed_types': allowed_types,
                'scanned_stocks': scan_result.get('scanned', 0),
            }

            # ════════════════════════════════════════════
            # GATE 7b: Event Calendar (earnings/div/RBI)
            # ════════════════════════════════════════════
            event_adjusted = scan_result.get('event_adjustments', 0)
            event_info = scan_result.get('events', {})
            event_restrictions = []
            for sym, prox in event_info.items():
                event_restrictions.extend(prox.get('restrictions', []))

            result['gates']['G7b_events'] = {
                'name': 'Event Calendar (earnings/div/RBI)',
                'status': 'WARN' if event_restrictions else 'PASS',
                'scores_adjusted': event_adjusted,
                'events_flagged': len(event_info),
                'restrictions': event_restrictions[:5],  # top 5
            }

            # ════════════════════════════════════════════
            # GATE 8: Greeks Filter (DTE-adaptive)
            # ════════════════════════════════════════════
            dte_weekly = scan_result.get('dte_weekly', 5)
            greeks_passed = []

            for s in regime_filtered:
                # DTE-adaptive theta/gamma threshold
                # Near expiry (1-2 DTE): theta/gamma naturally low, accept 0.1+
                # Far expiry (10+ DTE): require theta/gamma > 0.5
                if s.strategy_type in ('futures',):
                    greeks_passed.append(s)
                    continue

                if s.net_theta == 0 and s.net_gamma == 0:
                    greeks_passed.append(s)
                    continue

                # For long positions theta is negative (time decay hurts)
                # Only check theta/gamma for short premium positions
                if s.net_theta > 0:  # Selling premium
                    tg_ratio = abs(s.net_theta) / max(abs(s.net_gamma * 100), 0.01)
                    # Adaptive threshold based on DTE
                    min_tg = 0.1 + (dte_weekly - 1) * 0.05  # 0.1 at 1DTE, 0.55 at 10DTE
                    min_tg = min(min_tg, 0.5)  # cap at 0.5
                    if tg_ratio < min_tg:
                        continue  # Skip this strategy
                greeks_passed.append(s)

            result['gates']['G8_greeks'] = {
                'name': 'Greeks Filter (DTE-adaptive)',
                'status': 'PASS',
                'input': len(regime_filtered),
                'passed': len(greeks_passed),
                'dte_weekly': dte_weekly,
            }

            # ════════════════════════════════════════════
            # GATE 9: Bayesian Kelly Sizing
            # ════════════════════════════════════════════
            kelly_sized = []
            for s in greeks_passed:
                avg_prem = abs(s.net_premium) if s.net_premium != 0 else 50
                lot_size = s.lot_size if s.lot_size > 0 else 75
                margin = max(s.margin_required, 10000)

                k = self.kelly.optimal_lots(
                    strategy_type=s.strategy_type,
                    account_size=self.account_size,
                    avg_premium=avg_prem,
                    lot_size=lot_size,
                    margin_per_lot=margin,
                    regime_multiplier=regime_mult,
                )

                if k['lots'] > 0:
                    s.num_lots = k['lots']
                    # Scale all monetary values by lot count
                    kelly_sized.append(s)

            result['gates']['G9_kelly'] = {
                'name': 'Bayesian Kelly Sizing',
                'status': 'PASS' if kelly_sized else 'WARN',
                'input': len(greeks_passed),
                'sized': len(kelly_sized),
                'method': 'Bayesian (informed priors)',
            }

            # ════════════════════════════════════════════
            # GATE 10: Margin Check
            # ════════════════════════════════════════════
            margin_passed = []
            cumulative_margin = self.margin_used

            for s in kelly_sized:
                new_total = cumulative_margin + s.margin_required
                utilization = new_total / self.account_size

                if utilization > 0.85:
                    continue  # Skip — would exceed 85% utilization
                if utilization > 0.70:
                    # Reduce size
                    s.num_lots = max(1, s.num_lots // 2)

                margin_passed.append(s)
                cumulative_margin = new_total

            result['gates']['G10_margin'] = {
                'name': 'Margin Check',
                'status': 'PASS' if margin_passed else 'WARN',
                'input': len(kelly_sized),
                'passed': len(margin_passed),
                'current_margin': round(self.margin_used),
                'projected_margin': round(cumulative_margin),
                'utilization': round(cumulative_margin / self.account_size * 100, 1),
            }

            # ════════════════════════════════════════════
            # GATE 11: Drift Gate (ADWIN — persisted)
            # ════════════════════════════════════════════
            drift_status = self._evaluate_drift()

            if drift_status['action'] == 'BLOCK' and not tail_block:
                # Reduce to defined-risk only
                margin_passed = [s for s in margin_passed
                                 if s.strategy_type in ('spread',)]
                drift_status['applied'] = 'Blocked naked, kept spreads'
                self._drift_blocked_count += 1
            elif drift_status['action'] == 'REDUCE':
                for s in margin_passed:
                    s.num_lots = max(1, s.num_lots // 2)
                drift_status['applied'] = 'Halved all position sizes'

            result['gates']['G11_drift'] = {
                'name': 'Drift Gate (ADWIN)',
                'status': drift_status['action'],
                **drift_status,
            }

            # Save drift state
            self._save_drift_state()

            # ════════════════════════════════════════════
            # GATE 12: Portfolio Risk Aggregation
            # ════════════════════════════════════════════
            self.portfolio.clear()
            for s in margin_passed:
                self.portfolio.add(s)
            port_greeks = self.portfolio.aggregate()

            result['gates']['G12_portfolio'] = {
                'name': 'Portfolio Risk',
                'status': 'PASS' if not port_greeks.get('alerts') else 'WARN',
                **port_greeks,
            }

            # ════════════════════════════════════════════
            # FINAL SIGNAL
            # ════════════════════════════════════════════
            result['strategies'] = margin_passed[:20]
            result['gate_count'] = 12
            result['portfolio'] = port_greeks
            result['diagnostics'] = {
                'intelligence_level': self.intelligence_level,
                'confidence_cap': self.confidence_cap,
                'modules_active': {k:v for k,v in self.intelligence_modules.items()},
                'regime': regime,
                'macro_bias': macro['bias'],
                'macro_score': macro['score'],
                'vix': vix,
                'vrp': round(vrp_val, 1),
                'iv_rank': iv_rank,
                'tail_risk': tail_result['risk_level'],
                'drift_action': drift_status['action'],
                'garch_refits': self._garch_refit_count,
                'regime_retrains': self._regime_retrain_count,
                'drift_blocks': self._drift_blocked_count,
            }

            if margin_passed:
                result['final_signal'] = 'ACTIVE'
                result['top_strategy'] = {
                    'symbol': margin_passed[0].symbol,
                    'name': margin_passed[0].name,
                    'score': margin_passed[0].score,
                    'lots': margin_passed[0].num_lots,
                    'margin': margin_passed[0].margin_required,
                }
            else:
                result['final_signal'] = 'HOLD'
                result['hold_reason'] = self._determine_hold_reason(result)

            return result

        except Exception as e:
            import traceback
            result['error'] = str(e)
            result['traceback'] = traceback.format_exc()
            result['final_signal'] = 'ERROR'
            return result

    # ── Drift Evaluation ────────────────────────────────────

    def _evaluate_drift(self) -> dict:
        """Evaluate drift across all monitored streams."""
        if not self.drift_monitor:
            return {'action': 'PASS', 'reason': 'Drift monitoring disabled',
                    'active_drifts': [], 'risk_multiplier': 1.0}

        try:
            active = self.drift_monitor.active_drifts()
        except Exception:
            active = []

        n = len(active)
        if n == 0:
            return {'action': 'PASS', 'risk_multiplier': 1.0,
                    'active_drifts': [], 'reason': 'All models stable'}
        elif n == 1:
            return {'action': 'REDUCE', 'risk_multiplier': 0.5,
                    'active_drifts': active,
                    'reason': f'Drift on {active[0]} — reducing 50%'}
        else:
            return {'action': 'BLOCK', 'risk_multiplier': 0.0,
                    'active_drifts': active,
                    'reason': f'Multiple drifts ({", ".join(active)})'}

    def _determine_hold_reason(self, result: dict) -> str:
        """Trace back through gates to find why we're HOLD."""
        gates = result.get('gates', {})
        reasons = []
        if gates.get('G6_tail_risk', {}).get('status') == 'BLOCK':
            reasons.append(f"CRITICAL tail risk (CVaR {gates['G6_tail_risk'].get('cvar_95', 0):.2%})")
        if gates.get('G7_strategy', {}).get('regime_filtered', 0) == 0:
            reasons.append("No strategies pass regime filter")
        if gates.get('G9_kelly', {}).get('sized', 0) == 0:
            reasons.append("Kelly sizing rejected all trades")
        if gates.get('G10_margin', {}).get('passed', 0) == 0:
            reasons.append(f"Margin limit ({gates.get('G10_margin', {}).get('utilization', 0)}%)")
        if gates.get('G11_drift', {}).get('action') == 'BLOCK':
            reasons.append(f"Drift: {gates['G11_drift'].get('reason', '')}")
        return ' | '.join(reasons) if reasons else 'Low conviction across all gates'

    # ── Persistence ─────────────────────────────────────────

    def _save_drift_state(self):
        if self.drift_monitor:
            try:
                report = self.drift_monitor.report()
                report['garch_refit_count'] = self._garch_refit_count
                report['regime_retrain_count'] = self._regime_retrain_count
                report['drift_blocked_count'] = self._drift_blocked_count
                DriftPersistence.save(report)
            except Exception:
                pass

    def _load_drift_state(self):
        state = DriftPersistence.load()
        if state:
            self._garch_refit_count = state.get('garch_refit_count', 0)
            self._regime_retrain_count = state.get('regime_retrain_count', 0)
            self._drift_blocked_count = state.get('drift_blocked_count', 0)

    # ── Trade Recording ─────────────────────────────────────

    def record_outcome(self, strategy_type: str, pnl: float, details: dict = None):
        """Record closed trade for Bayesian Kelly updating."""
        self.kelly.record_trade(strategy_type, pnl)
        print(f"  📝 Recorded {strategy_type}: Rs {pnl:+,.0f} "
              f"({len(self.kelly.trade_history.get(strategy_type, []))} trades)")

    # ── Diagnostics ─────────────────────────────────────────

    def drift_status(self) -> dict:
        """Return drift diagnostics for external consumers."""
        if not self.drift_monitor:
            return {'status': 'disabled'}
        try:
            return self.drift_monitor.report()
        except Exception:
            return {'status': 'error'}

    # ── Pretty Print ────────────────────────────────────────

    def print_report(self, result: dict):
        """Comprehensive gate-by-gate report."""
        print("\n" + "═" * 90)
        print(f"  🧠 AetherNEXUS {result.get('version', self.VERSION)} — "
              f"{result.get('gate_count', 0)}-Gate Pipeline Report")
        print(f"  {result.get('timestamp', '')}")
        print("═" * 90)

        # Gate status summary
        gates = result.get('gates', {})
        print(f"\n  📋 GATE STATUS")
        for key, gate in gates.items():
            status = gate.get('status', '?')
            icon = '✅' if status == 'PASS' else ('⚠️' if status in ('WARN', 'REDUCE') else '🛑')
            extra = ''
            if key == 'G2_macro':
                extra = f" — {gate.get('score', 0):.1f}/100 {gate.get('bias', '?')}"
            elif key == 'G3_regime':
                extra = f" — {gate.get('regime', '?')} (conf {gate.get('confidence', 0):.2f})"
            elif key == 'G4_volatility':
                extra = f" — VRP {gate.get('vrp', 0):+.1f}, {gate.get('term_structure', '?')}"
            elif key == 'G5_iv_surface':
                extra = f" — Rank {gate.get('iv_rank', 0):.0f} → {gate.get('signal', '?')}"
            elif key == 'G6_tail_risk':
                extra = f" — {gate.get('risk_level', '?')}"
            elif key == 'G7_strategy':
                liq_rej = gate.get('liq_rejected', 0)
                liq_str = f", {liq_rej} liq-rejected" if liq_rej > 0 else ""
                extra = f" — {gate.get('generated', 0)} gen, {gate.get('regime_filtered', 0)} filtered{liq_str}"
            elif key == 'G7b_events':
                adj = gate.get('scores_adjusted', 0)
                rest = gate.get('restrictions', [])
                extra = f" — {adj} adjusted" if adj else " — clear"
                if rest:
                    extra += f", {len(rest)} restrictions"
            elif key == 'G9_kelly':
                extra = f" — {gate.get('sized', 0)} sized ({gate.get('method', '')})"
            elif key == 'G10_margin':
                extra = f" — {gate.get('utilization', 0):.0f}% used"
            elif key == 'G11_drift':
                extra = f" — {gate.get('reason', '')}"

            print(f"     {icon} {gate.get('name', key)}{extra}")

        # Event restrictions (if any)
        event_gate = gates.get('G7b_events', {})
        restrictions = event_gate.get('restrictions', [])
        if restrictions:
            print(f"\n  📅 EVENT RESTRICTIONS:")
            for r in restrictions[:5]:
                print(f"     ⚠️ {r}")

        # Final signal
        sig = result.get('final_signal', 'HOLD')
        print(f"\n  {'═'*86}")
        if sig == 'ACTIVE':
            top = result.get('top_strategy', {})
            print(f"  ✅ SIGNAL: ACTIVE — {len(result.get('strategies', []))} strategies ready")
            if top:
                print(f"     Best: {top.get('symbol', '?')} — {top.get('name', '?')} "
                      f"(score {top.get('score', 0):.0f})")
        elif sig == 'HOLD':
            print(f"  ⏸️  SIGNAL: HOLD — {result.get('hold_reason', 'No reason')}")
        else:
            print(f"  ❌ SIGNAL: {sig} — {result.get('error', 'Unknown error')}")

        # Top strategies
        strats = result.get('strategies', [])
        if strats:
            print(f"\n  {'─'*86}")
            print(f"  🏆 APPROVED STRATEGIES")
            print(f"  {'─'*86}")
            print(f"  {'#':>2} {'Sc':>4} {'Symbol':10} {'Strategy':40} "
                  f"{'Lots':>4} {'Margin':>10}")
            print(f"  {'─'*86}")
            for i, s in enumerate(strats[:10], 1):
                print(f"  {i:2d} {s.score:4.0f} {s.symbol:10} {s.name:40} "
                      f"{s.num_lots:4d} Rs{s.margin_required:>9,.0f}")

        # Portfolio
        pg = result.get('portfolio', {})
        if pg and pg.get('positions', 0) > 0:
            ne = pg.get('nifty_equiv_lots', 0)
            print(f"\n  📊 PORTFOLIO: Δ={pg.get('delta', 0):+,.0f} "
                  f"Θ={pg.get('theta', 0):+,.0f}/d V={pg.get('vega', 0):+,.0f} "
                  f"| NIFTY-equiv: {ne:+.0f} lots")
            for a in pg.get('alerts', []):
                print(f"     ⚠️ {a}")

        # Diagnostics
        diag = result.get('diagnostics', {})
        if diag:
            intel = diag.get('intelligence_level', 100)
            cap = diag.get('confidence_cap', 100)
            if intel < 100:
                print(f"\n  ⚠️ INTELLIGENCE: {intel}% — confidence capped at {cap:.0f}")
            print(f"  🔬 Regime: {diag.get('regime', '?')} | "
                  f"Macro: {diag.get('macro_score', 0):.0f} ({diag.get('macro_bias', '?')}) | "
                  f"VRP: {diag.get('vrp', 0):+.1f} | IVR: {diag.get('iv_rank', 0):.0f} | "
                  f"Tail: {diag.get('tail_risk', '?')}")
            if diag.get('garch_refits', 0) or diag.get('regime_retrains', 0):
                print(f"     Auto-fixes: GARCH×{diag['garch_refits']} "
                      f"Regime×{diag['regime_retrains']} "
                      f"Drift-blocks×{diag.get('drift_blocks', 0)}")

        print("\n" + "═" * 90)


# ═══════════════════════════════════════════════════════════════
#  STANDALONE ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n🚀 AetherNEXUS v5.0 — Research-Grade Orchestrator\n")

    try:
        import yfinance as yf
        import sys
        sys.path.insert(0, 'models')

        nexus = AetherNEXUS(account_size=200000)
        nexus.set_flows(fii=-972, dii=1667)

        # Fetch data
        print("\n  Fetching NIFTY + VIX...")
        nifty = yf.download('^NSEI', period='1y', progress=False)
        vix_d = yf.download('^INDIAVIX', period='1y', progress=False)
        vix = float(vix_d['Close'].values.flatten()[-1]) if len(vix_d) > 0 else 15.0
        vix_h = vix_d['Close'].values.flatten() if len(vix_d) > 0 else np.array([15])
        nc = nifty['Close'].values.flatten()
        nmom = (nc[-1] - nc[-21]) / nc[-21] if len(nc) > 21 else 0

        nexus.set_price_history('nifty', nc)

        # Fetch stocks
        syms = [s + '.NS' for s in list(FNO_LOT_SIZE.keys())[:25]
                if s not in ('NIFTY', 'BANKNIFTY', 'FINNIFTY')]
        print(f"  Fetching {len(syms)} F&O stocks...")
        sd = {}
        for s in syms:
            try:
                d = yf.download(s, period='6mo', progress=False)
                if len(d) > 30:
                    sd[s] = d
            except Exception:
                pass
        print(f"  Loaded {len(sd)} stocks")

        # Run pipeline
        result = nexus.generate_signal(
            stock_data=sd,
            equity_signals=[],
            vix=vix,
            vix_history=vix_h,
            nifty_prices=nc,
            nifty_momentum=nmom,
        )

        nexus.print_report(result)

    except Exception as e:
        print(f"  Error: {e}")
        import traceback
        traceback.print_exc()
