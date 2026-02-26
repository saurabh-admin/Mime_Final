# MIME V8 — Master Workflow Guide

## Your Files

Place ALL these files in your repo folder (`C:\ClaudeTrading\`):

```
C:\ClaudeTrading\
│
├── FIRST_TIME_SETUP.bat      ← Double-click ONCE to install everything
│
├── RUN_DAILY.bat              ← Double-click every evening after 3:30 PM
├── RUN_WEEKLY_RETRAIN.bat     ← Double-click every Saturday/Sunday
├── RUN_HEALTH_CHECK.bat       ← Double-click anytime to check status
│
├── daily_signals.py           ← Generates tomorrow's trade signals
├── weekly_retrain.py          ← Retrains models with fresh data
├── model_health.py            ← Quick diagnostic check
├── train_v3.py                ← Full training with anti-collapse fixes
│
├── features_v2.py             ← 10 orthogonal features
├── reward_v2.py               ← 3 reward functions
├── ensemble_engine.py         ← 3-model ensemble
├── elite_training_roadmap.py  ← Phase-by-phase training pipeline
├── main.py                    ← FastAPI server (31 endpoints)
│
├── mime_env\                  ← Virtual environment (created by setup)
├── models_ensemble\           ← Trained model weights (created by training)
├── data_cache\                ← Cached data and configs
└── daily_output\              ← Daily signal JSON files
```

---

## First Time (One-Time Setup)

**Double-click `FIRST_TIME_SETUP.bat`**

This creates the virtual environment, installs all packages, and runs the initial training. Takes about 20-30 minutes total. You only do this once.

Or manually in Command Prompt:

```
cd C:\ClaudeTrading
python -m venv mime_env
mime_env\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "numpy<2.0" pandas scipy scikit-learn yfinance fastapi uvicorn pyarrow aiohttp
python train_v3.py
```

---

## Daily Routine (2 minutes)

**When:** Every trading day, after 3:30 PM IST (market close)

**Double-click `RUN_DAILY.bat`**

Or manually:

```
cd C:\ClaudeTrading
mime_env\Scripts\activate
python daily_signals.py
```

**What it does:**
1. Downloads latest prices for 34 stocks + NIFTY/VIX/Gold/S&P
2. Computes 10 features per stock
3. Runs 3-model ensemble vote (Momentum / MeanReversion / RiskAdjusted)
4. Shows BUY/SELL/HOLD for each stock with entry, stop-loss, targets
5. NIFTY options strategy recommendation
6. Sector heatmap
7. Saves results to `daily_output/signals_YYYYMMDD.json`

**Time:** ~2 minutes (mostly downloading data)

**What to look for:**
- How many BUYs vs SELLs vs HOLDs
- Any STRONG BUY (all 3 models agree) = highest conviction
- Check the regime (BULLISH / BEARISH / SIDEWAYS) before deciding size
- Always use the stop-loss levels it provides

---

## Weekly Routine (15-30 minutes)

**When:** Every Saturday or Sunday

**Double-click `RUN_WEEKLY_RETRAIN.bat`**

Or manually:

```
cd C:\ClaudeTrading
mime_env\Scripts\activate
python weekly_retrain.py
```

**What it does:**
1. Downloads fresh 5-year data for all stocks
2. Builds 50-dimensional feature matrix
3. Trains 3 new models (momentum, mean-reversion, risk-adjusted)
4. Tests on held-out data (last 20%)
5. If new models are better → deploys them
6. If new models are worse → keeps old ones (automatic rollback)
7. Logs results to `data_cache/training_history.json`

**Time:** ~15 minutes (quick), ~30 minutes (with `--full` flag for permutation test)

**What to look for:**
- Action distribution: B=30-40% S=25-35% H=30-40% = HEALTHY
- Action distribution: B=90% S=5% H=5% = COLLAPSED (needs fix)
- Win Rate > 48% and Profit Factor > 1.0 = model gets deployed
- "DEPLOYED" message at the end = success

---

## Monthly Deep Check (30 minutes)

**When:** First weekend of each month

```
cd C:\ClaudeTrading
mime_env\Scripts\activate
python weekly_retrain.py --full
```

The `--full` flag adds a 1,000-shuffle permutation test that proves the edge is real (not random). If p-value > 0.05, the model may be degrading and needs investigation.

---

## Anytime Health Check (30 seconds)

**Double-click `RUN_HEALTH_CHECK.bat`**

Shows: are models trained? How old are they? Is performance trending up or down? What should you run next?

---

## Complete Schedule

```
┌──────────────────────────────────────────────────────────┐
│  MONDAY-FRIDAY (after 3:30 PM):                          │
│     Double-click RUN_DAILY.bat                           │
│     → Read signals, plan tomorrow's trades               │
│                                                          │
│  SATURDAY or SUNDAY:                                     │
│     Double-click RUN_WEEKLY_RETRAIN.bat                  │
│     → Models retrain with latest week's data             │
│                                                          │
│  FIRST WEEKEND OF MONTH:                                 │
│     Run: python weekly_retrain.py --full                 │
│     → Full validation with permutation test              │
│                                                          │
│  ANYTIME:                                                │
│     Double-click RUN_HEALTH_CHECK.bat                    │
│     → Quick status check                                 │
└──────────────────────────────────────────────────────────┘
```

---

## Troubleshooting

**"python is not recognized"** → You need to activate the environment first: `mime_env\Scripts\activate`

**"No module named torch"** → Same fix: activate first. If still fails: `pip install torch --index-url https://download.pytorch.org/whl/cpu`

**"Models NOT found"** → Run `python train_v3.py` first to create initial models

**Action distribution shows 90%+ on one action** → Model collapsed. Run `python train_v3.py` to retrain with anti-collapse measures

**"KEEPING old models"** → New retrain didn't beat the old one. This is normal sometimes. Old models keep running.

**Daily signals show 0 BUY signals** → The model thinks nothing is worth buying today. This is often correct — the best trade is no trade.

**yfinance download errors** → Check internet connection. Some symbols get delisted; the scripts handle this automatically.

---

## Signal Interpretation Guide

| Signal | Confidence | What It Means | Action |
|--------|-----------|---------------|--------|
| STRONG BUY | HIGH | All 3 models agree BUY | Trade with 2-3% of capital |
| BUY | MEDIUM | 2 of 3 models agree BUY | Trade with 1-1.5% of capital |
| HOLD | LOW | Models disagree | No trade — stay cash |
| SELL | MEDIUM | 2 of 3 models agree SELL | Avoid long / consider short |
| STRONG SELL | HIGH | All 3 models agree SELL | Strong avoid / short candidate |

**Rule: When in doubt, HOLD.** The ensemble's main strength is knowing when NOT to trade.
