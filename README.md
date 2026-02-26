# MIME — Mathematical Intelligent Market Engine

A quantitative trading system for Indian equities (NIFTY 50), options (NSE), and crypto (Deribit), built on 73 mathematical models spanning 1871–2024.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    FastAPI Server (main.py)                  │
├──────────┬──────────┬──────────┬──────────┬─────────────────┤
│  Aether  │  Core    │  Quant   │  ECS     │  Backtester     │
│  Options │  Nexus   │  Engine  │  Crypto  │  Spot+Options   │
│  v3.1    │  v3 A2C  │  73 mods │  GEX+IV  │                 │
├──────────┴────┬─────┴──────────┴──────────┴─────────────────┤
│    Quant Integration (quant_integration.py)                  │
│    Extracts 32 features from mathematical models             │
├───────────────┼──────────────────────────────────────────────┤
│  Risk Manager │  Data Fetcher (cached)  │  Traders (S/O/F)  │
└───────────────┴─────────────────────────┴────────────────────┘
```

## Modules

| Module | File | Description |
|--------|------|-------------|
| **Quant Engine** | `quant_engine.py` | 73 mathematical models: Bachelier → Rough Volatility |
| **Quant Integration** | `quant_integration.py` | Extracts 32 features from models for neural net + Aether |
| **Aether Options** | `aether_options_model.py` | NSE option chain → PCR, max pain, IV skew → naked selling signals |
| **Core Nexus v3** | `core_nexus_v3.py` | Actor-Critic RL agent using real 32D quant features |
| **ECS Crypto** | `ecs_crypto_model.py` | Deribit GEX + skew momentum for BTC/ETH |
| **Backtester** | `backtester.py` | Walk-forward backtest for spot + simulated options |
| **Risk Manager** | `risk_manager.py` | Kelly, vol-sizing, drawdown tracking, position limits |
| **Data Fetcher** | `data_fetcher.py` | Cached yfinance with validation |
| **Traders** | `traders/` | Spot, Options, Futures execution interfaces |

## 73 Mathematical Models

**Foundations (v1):** Bachelier, GBM, Markowitz, CAPM, Black-Scholes, Greeks, CRR, Monte Carlo, GARCH, Heston, Fama-French, Momentum, VaR/CVaR, Kelly, Mandelbrot, Vasicek

**Stochastic Calculus (v2):** Itô, Girsanov, Feynman-Kac, FTAP, Martingale, OU, Jump Diffusion, Dupire, SABR, Black-Litterman, Kalman, HMM, EVT, Copulas, FFT, Finite Diff, Stochastic Dominance, Entropy, Benford, Fibonacci, Hurst, Wavelets, Granger, LSM, Risk Parity, Taylor, CLT

**Microstructure & Modern (v3):** Hawkes, Avellaneda-Stoikov, Almgren-Chriss, Kyle Lambda, Variance Gamma, fBM, Nelson-Siegel, DCC, PCA/RMT, Bayesian, Bootstrap, LASSO/Ridge, Bollinger, RSI, MACD, Nash, Performance Metrics, Concentration, Q-Learning, MCMC

## Quick Start

```bash
pip install -r requirements.txt
python test_integration.py      # Run tests
python backtester.py            # Run NIFTY backtest
python train_core_nexus_v3.py   # Train RL agent on 5Y data
uvicorn main:app --reload       # Start API server
```

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | Dashboard |
| `GET /signals` | Core Nexus signals (quant + neural) |
| `GET /aether` | Aether options signals (live NSE chain) |
| `GET /quant-features` | Raw 73-model feature extraction |
| `GET /ecs-crypto` | BTC/ETH GEX + skew signals |
| `GET /backtest` | Run spot + options backtest |
| `GET /risk` | Portfolio risk dashboard |
| `GET /health` | System health check |

## Key Design Decisions

1. **All modules connected** — Quant engine features flow into both Aether and Core Nexus
2. **Real 32D features** — Every neural net input comes from actual mathematical computation (no placeholders)
3. **Proper A2C** — Advantage Actor-Critic with value baseline, entropy regularization, gradient clipping
4. **Backtesting first** — Every signal strategy can be validated before live deployment
5. **Risk at every layer** — Kelly sizing, vol-targeting, drawdown limits, VIX filters, DTE filters
