"""
models/ package — Re-exports root-level modules for aether_nexus_wrapper.py
and drift_integration.py compatibility.

These files (volatility_engine.py, regime_detector.py, etc.) live at project
root but are imported as models.xxx by downstream consumers.

This package bridges that gap with re-exports. If you add a new root-level
module that needs to be importable as models.xxx, add a re-export line here.
"""

# ── Re-export root-level modules ─────────────────────────────
# Each root-level .py file gets a re-export so that:
#   from models.volatility_engine import VolatilityEngine
# resolves to the file at project root, not inside models/

from volatility_engine import (
    BlackScholesModel,
    GARCHForecaster,
    VarianceRiskPremium,
    VolatilityEngine,
)

from regime_detector import (
    RegimeDetector,
    DetrendedFluctuationAnalysis,
)

from greeks_engine import (
    GreeksCalculator,
    PortfolioGreeks,
)

from kelly_sizing import (
    KellyCriterion,
)

from tail_risk import (
    TailRiskShield,
)