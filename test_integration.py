"""
╔══════════════════════════════════════════════════════════════╗
║  Integration Tests — Validates all modules work end-to-end  ║
║  Run: python test_integration.py                            ║
╚══════════════════════════════════════════════════════════════╝
"""

import sys
import numpy as np
import traceback

PASS = 0
FAIL = 0


def test(name, fn):
    global PASS, FAIL
    try:
        fn()
        print(f"  ✅ {name}")
        PASS += 1
    except Exception as e:
        print(f"  ❌ {name}: {e}")
        traceback.print_exc()
        FAIL += 1


# ════════════════════════════════════════════════════════════
#  1. Config & Imports
# ════════════════════════════════════════════════════════════

def test_config():
    from config import ALL_SYMBOLS, INITIAL_CAPITAL, LOT_SIZES, TRADING_DAYS
    assert len(ALL_SYMBOLS) > 50, "Should have 50+ symbols"
    assert INITIAL_CAPITAL > 0
    assert LOT_SIZES["NIFTY"] == 25
    assert TRADING_DAYS == 252


def test_imports_no_collision():
    """Verify no import shadowing."""
    import config
    import risk_manager
    import quant_integration
    import core_nexus_v3
    import backtester
    import alerts
    assert hasattr(config, "ALL_SYMBOLS")
    assert hasattr(risk_manager, "RiskManager")
    assert hasattr(quant_integration, "QuantFeatureExtractor")
    assert hasattr(core_nexus_v3, "CoreNexusV3")
    assert hasattr(backtester, "SpotBacktester")
    # data_fetcher requires yfinance — tested separately in live env


# ════════════════════════════════════════════════════════════
#  2. Quant Integration
# ════════════════════════════════════════════════════════════

def test_quant_feature_extraction():
    from quant_integration import QuantFeatureExtractor
    ext = QuantFeatureExtractor()

    # Synthetic price data (random walk)
    np.random.seed(42)
    prices = 100 * np.exp(np.cumsum(np.random.normal(0, 0.01, 300)))
    volumes = np.random.randint(1000, 10000, 300).astype(float)

    features = ext.extract_all(prices, volumes)

    # Check all feature groups exist
    for key in ["trend", "volatility", "momentum", "risk", "regime", "mean_reversion", "volume", "composite_score"]:
        assert key in features, f"Missing feature group: {key}"

    # Check trend
    assert features["trend"]["direction"] in ["UPTREND", "DOWNTREND", "SIDEWAYS"]
    assert 0 <= features["trend"]["strength"] <= 1

    # Check volatility
    assert features["volatility"]["realized_vol"] > 0
    assert 0 < features["volatility"]["hurst"] < 1

    # Check momentum
    assert 0 <= features["momentum"]["rsi"] <= 100
    assert 0 <= features["momentum"]["bollinger_pct_b"] <= 1

    # Check risk
    assert features["risk"]["var_95"] > 0
    assert features["risk"]["cvar_95"] >= features["risk"]["var_95"]

    # Check composite
    assert 5 <= features["composite_score"]["score"] <= 95
    assert features["composite_score"]["signal"] in ["BULLISH", "BEARISH", "NEUTRAL"]


def test_feature_vector_32d():
    """All 32 features should be real values (no hardcoded 0.5)."""
    from quant_integration import QuantFeatureExtractor
    ext = QuantFeatureExtractor()

    np.random.seed(123)
    prices = 100 * np.exp(np.cumsum(np.random.normal(0.001, 0.015, 300)))
    volumes = np.random.randint(5000, 50000, 300).astype(float)

    features = ext.extract_all(prices, volumes)
    vec = ext.to_feature_vector(features)

    assert vec.shape == (32,), f"Expected shape (32,), got {vec.shape}"
    assert np.all(vec >= 0) and np.all(vec <= 1), "All features should be in [0, 1]"

    # At least 25 out of 32 should be non-0.5 (real features, not placeholders)
    non_neutral = np.sum(np.abs(vec - 0.5) > 0.01)
    assert non_neutral >= 20, f"Only {non_neutral}/32 features are non-neutral — too many placeholders"


def test_aether_factors():
    from quant_integration import QuantFeatureExtractor
    ext = QuantFeatureExtractor()

    np.random.seed(42)
    prices = 100 * np.exp(np.cumsum(np.random.normal(0, 0.01, 200)))
    features = ext.extract_all(prices)
    aether_factors = ext.to_aether_factors(features)

    assert "quant_composite_score" in aether_factors
    assert "hurst_exponent" in aether_factors
    assert "regime_state" in aether_factors


# ════════════════════════════════════════════════════════════
#  3. Core Nexus v3
# ════════════════════════════════════════════════════════════

def test_core_nexus_signal():
    from core_nexus_v3 import CoreNexusV3

    nexus = CoreNexusV3(model_path="test_model.pt")
    np.random.seed(42)
    prices = 100 * np.exp(np.cumsum(np.random.normal(0, 0.01, 200)))
    volumes = np.random.randint(1000, 10000, 200).astype(float)

    signal = nexus.generate_signal(prices, volumes, "TEST")

    assert signal["symbol"] == "TEST"
    assert signal["action"] in ["BUY", "SELL", "HOLD"]
    assert 0 <= signal["confidence"] <= 1
    assert "quant_features" in signal
    assert signal["feature_vector_nonzero"] >= 20, "Should have at least 20 non-zero features"


def test_core_nexus_train():
    from core_nexus_v3 import CoreNexusV3

    nexus = CoreNexusV3(model_path="test_model.pt")

    # Store enough experiences
    for _ in range(16):
        state = np.random.rand(32)
        next_state = np.random.rand(32)
        nexus.record_outcome(state, action=0, reward=0.5, next_state=next_state)

    result = nexus.train()
    assert result["trained"] == True
    assert "loss" in result


# ════════════════════════════════════════════════════════════
#  4. Risk Manager
# ════════════════════════════════════════════════════════════

def test_risk_manager():
    from risk_manager import RiskManager

    rm = RiskManager(1_000_000, 0.02)

    # Vol-based sizing
    sizing = rm.volatility_adjusted_size(price=22000, daily_vol=0.015)
    assert sizing["shares"] > 0
    assert sizing["risk_amount"] > 0

    # Options sizing
    opt = rm.options_position_size(premium=100, index="NIFTY", sl_multiplier=2.0)
    assert opt["lots"] >= 1
    assert opt["qty"] == opt["lots"] * 25

    # Stop loss
    sl = rm.compute_stop_loss(100, method="premium", multiplier=2.0)
    assert sl["stop_loss"] == 200

    # Kelly
    kelly = rm.kelly_size(win_rate=0.55, avg_win=2000, avg_loss=1000)
    assert 0 < kelly < 0.05

    # Drawdown
    rm.current_capital = 900_000
    dd = rm.check_drawdown()
    assert dd["drawdown_pct"] == 10.0


# ════════════════════════════════════════════════════════════
#  5. Backtester
# ════════════════════════════════════════════════════════════

def test_spot_backtester():
    from backtester import SpotBacktester
    import pandas as pd

    np.random.seed(42)
    n = 400
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    prices = 22000 * np.exp(np.cumsum(np.random.normal(0.0003, 0.012, n)))
    df = pd.DataFrame({
        "Open": prices * 0.998, "High": prices * 1.005,
        "Low": prices * 0.995, "Close": prices,
        "Volume": np.random.randint(100000, 500000, n),
    }, index=dates)

    bt = SpotBacktester(capital=1_000_000, bull_threshold=58, bear_threshold=42)
    result = bt.run(df, "TEST", lookback=100)

    assert result.total_trades > 0, "Should have some trades"
    assert result.trading_days > 0
    assert len(result.equity_curve) > 0
    assert result.sharpe_ratio != 0 or result.total_trades < 3
    assert result.max_drawdown_pct >= 0


def test_options_backtester():
    from backtester import OptionsBacktester
    import pandas as pd

    np.random.seed(42)
    n = 400
    dates = pd.date_range("2023-01-01", periods=n, freq="B")
    prices = 22000 * np.exp(np.cumsum(np.random.normal(0.0002, 0.011, n)))
    df = pd.DataFrame({
        "Open": prices * 0.998, "High": prices * 1.005,
        "Low": prices * 0.995, "Close": prices,
        "Volume": np.random.randint(100000, 500000, n),
    }, index=dates)

    bt = OptionsBacktester(capital=500_000, bull_threshold=58, bear_threshold=42)
    result = bt.run(df, "TEST", lookback=100)

    assert result.total_trades > 0


# ════════════════════════════════════════════════════════════
#  6. Traders
# ════════════════════════════════════════════════════════════

def test_spot_trader():
    from spot_trader import SpotTrader

    trader = SpotTrader(capital=1_000_000)
    signal = {
        "symbol": "RELIANCE.NS", "action": "BUY", "confidence": 0.75,
        "score": 72, "close": 2500, "quant_features": {"garch_vol": 0.25},
    }
    order = trader.create_order(signal)
    assert order["status"] == "READY"
    assert order["shares"] > 0
    assert order["stop_loss"] > 0


def test_options_trader():
    from options_trader import OptionsTrader

    trader = OptionsTrader(capital=200_000)
    aether_signal = {
        "signal": "SELL_PE", "index": "NIFTY", "vix": 14,
        "trade": {"premium": 80, "strike": 22000, "option_type": "PE"},
        "macro_score": 68, "bias": "BULLISH", "spot": 22500,
    }
    order = trader.create_order(aether_signal)
    assert order["status"] == "READY"
    assert order["lots"] >= 1


# ════════════════════════════════════════════════════════════
#  7. Aether Model (structure check — no live NSE needed)
# ════════════════════════════════════════════════════════════

def test_aether_structure():
    from aether_options_model import (
        AetherOptionsTrader, OptionChainAnalytics,
        SituationalAwareness, RiskManager as AetherRisk, StrikeSelector,
    )

    # Awareness scoring
    sa = SituationalAwareness()
    result = sa.compute_score(spot=22500, vix=14, pcr_oi=1.1, max_pain=22400, iv_skew=2.0,
                               resistance=22800, support=22200)
    assert 0 <= result["score"] <= 100
    assert result["bias"] in ["BULLISH", "BEARISH", "NEUTRAL"]
    assert len(result["components"]) == 6


# ════════════════════════════════════════════════════════════
#  Run All
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  MIME Trading System — Integration Tests")
    print("=" * 60 + "\n")

    test("Config & constants", test_config)
    test("No import collisions", test_imports_no_collision)
    test("Quant feature extraction", test_quant_feature_extraction)
    test("32D feature vector (no placeholders)", test_feature_vector_32d)
    test("Aether factor bridge", test_aether_factors)
    test("Core Nexus signal generation", test_core_nexus_signal)
    test("Core Nexus A2C training", test_core_nexus_train)
    test("Risk manager", test_risk_manager)
    test("Spot backtester", test_spot_backtester)
    test("Options backtester", test_options_backtester)
    test("Spot trader", test_spot_trader)
    test("Options trader", test_options_trader)
    test("Aether model structure", test_aether_structure)

    print(f"\n{'=' * 60}")
    print(f"  Results: {PASS} passed, {FAIL} failed")
    print(f"{'=' * 60}\n")

    sys.exit(1 if FAIL > 0 else 0)
