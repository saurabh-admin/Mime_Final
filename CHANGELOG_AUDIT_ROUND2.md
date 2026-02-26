# MIME Trading System — Audit Round 2 Changelog

**Date:** 2026-02-23
**Scope:** 21 files audited (continuation from previous audit of 8 files)

---

## 🐛 Bugs Fixed

### 1. `pyproject.toml` — numpy version cap missing (HIGH)

**Problem:** `numpy>=1.24.0` had no upper bound. Running `pip install .` would install numpy 2.x, which introduces breaking API changes (e.g., removed `np.float`, changed dtype behavior). The `requirements.txt` was already fixed in the previous audit to pin `<2.0`, but `pyproject.toml` was missed.

**Fix:**
```diff
- "numpy>=1.24.0",
+ "numpy>=1.24.0,<2.0",
```

### 2. `pyproject.toml` — Broken entrypoint `mime-train` (HIGH)

**Problem:** `mime-train = "train_core_nexus_v3:main"` references a function `main()` that doesn't exist. The training script only has `train()`.

**Fix:**
```diff
- mime-train = "train_core_nexus_v3:main"
+ mime-train = "train_core_nexus_v3:train"
```

### 3. `pyproject.toml` — Broken entrypoint `mime-backtest` (HIGH)

**Problem:** `mime-backtest = "backtester:main"` references a function `main()` that doesn't exist. The backtest code was inside an `if __name__ == "__main__"` block with no callable function.

**Fix:** Changed entrypoint to `backtester:run_backtest_cli` and added the function:
```python
def run_backtest_cli():
    """CLI entrypoint for running backtests."""
    import yfinance as yf
    # ... (extracted from __main__ block)

if __name__ == "__main__":
    run_backtest_cli()
```

### 4. `core_nexus_v3.py` — `torch.load` with `weights_only=False` (MEDIUM)

**Problem:** Line 170 used `weights_only=False`, which allows arbitrary code execution via pickle deserialization. If a malicious `.pt` file is loaded, it can execute arbitrary Python code.

**Fix:**
```diff
- ckpt = torch.load(path, map_location=device, weights_only=False)
- self.network.load_state_dict(ckpt["network"])
- self.optimizer.load_state_dict(ckpt["optimizer"])
+ ckpt = torch.load(path, map_location=device, weights_only=True)
+ self.network.load_state_dict(ckpt["network"])
+ # Optimizer state rebuilt from scratch on next training step
```

### 5. `core_nexus_v3.py` — Global instantiation loads PyTorch at import (MEDIUM)

**Problem:** `core_nexus_v3 = CoreNexusV3()` at module level triggers PyTorch model loading whenever any file imports from `core_nexus_v3`. This slows startup of unrelated modules (e.g., `main.py` importing config).

**Fix:** Replaced with lazy singleton pattern:
```python
_core_nexus_v3_instance = None

def _get_core_nexus():
    global _core_nexus_v3_instance
    if _core_nexus_v3_instance is None:
        _core_nexus_v3_instance = CoreNexusV3()
    return _core_nexus_v3_instance
```

---

## ⚠️ Code Quality Improvements

### 6. `aether_options_model.py` — Bare `except:` clauses (4 instances)

**Problem:** Lines 98, 106, 118, 127 used bare `except:` which catches `SystemExit`, `KeyboardInterrupt`, and `GeneratorExit` — preventing clean shutdowns.

**Fix:** Changed all to `except Exception:`.

### 7. `aether_options_model.py` — Global warning suppression

**Problem:** `warnings.filterwarnings("ignore")` suppresses ALL warnings including critical runtime warnings.

**Fix:** Narrowed to specific categories:
```python
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
```

### 8. `ecs_crypto_model.py` — Same global warning suppression

**Fix:** Same narrowing as above.

### 9. `logging_config.py` — Deprecated `datetime.utcnow()`

**Problem:** `datetime.utcnow()` is deprecated in Python 3.12+ (PEP 587). Returns naive datetime without timezone info.

**Fix:**
```diff
- from datetime import datetime
+ from datetime import datetime, timezone
  ...
- "timestamp": datetime.utcnow().isoformat() + "Z",
+ "timestamp": datetime.now(timezone.utc).isoformat(),
```

---

## ✅ Files Audited — No Issues Found

| File | Size | Notes |
|------|------|-------|
| `config.py` | 3.5K | Well-structured, env vars for secrets |
| `alerts.py` | 1.5K | Clean Telegram integration |
| `risk_manager.py` | 11K | Solid Kelly sizing, risk filters correct |
| `kelly_sizing.py` | 12K | Math correct, proper clamping, Monte Carlo validation |
| `tail_risk.py` | 15K | VaR/CVaR correct, Cornish-Fisher expansion solid |
| `greeks_engine.py` | 13K | BSM Greeks formulas correct, expiry edge case handled |
| `volatility_engine.py` | 18K | BSM, GARCH(1,1), VRP all correct |
| `options_trader.py` | 4K | Clean integration with risk manager |
| `futures_trader.py` | 2.5K | Clean |
| `spot_trader.py` | 3.5K | Clean |
| `train_core_nexus_v3.py` | 5K | Proper walk-forward, no look-ahead bias |
| `quant_engine.py` | 96K | All behind `__main__`, no global state |
| `quant_integration.py` | 24K | Lightweight global singleton (acceptable) |
| `test_integration.py` | 15K | Comprehensive test coverage |
| `aethertrader_architecture.py` | 24K | Documentation only, no code |

---

## Known Acceptable Patterns

These were flagged during review but are intentionally kept:

1. **Local `RiskManager` class in `aether_options_model.py` and `quant_engine.py`** — These shadow the global `risk_manager.py` class but the modules are self-contained. Adding comments to clarify would help.

2. **Global `quant_features = QuantFeatureExtractor()` in `quant_integration.py`** — Lightweight pure-Python object, no PyTorch dependency, acceptable.

---

## Complete Audit Coverage

| Phase | Files | Status |
|-------|-------|--------|
| Round 1 (previous) | `drift_detector.py`, `drift_integration.py`, `main.py`, `aether_nexus_wrapper.py`, `regime_detector.py`, `__init__.py`, `data_fetcher.py`, `requirements.txt` | ✅ |
| Round 2 (this) | All remaining 21 files | ✅ |
| **Total** | **29 files** | **✅ Complete** |
