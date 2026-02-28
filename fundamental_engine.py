"""
╔══════════════════════════════════════════════════════════════════════════╗
║  MIME — Fundamental Analysis Engine v1.1                                ║
║  Institutional-Grade Financial Statement Analysis                       ║
║                                                                         ║
║  Covers every metric a bank/institution checks before investing:        ║
║  • Valuation (P/E, P/B, P/S, EV/EBITDA, PEG, FCF yield)              ║
║  • Profitability (EPS, ROE, ROA, ROIC, margins)                        ║
║  • Growth (revenue, EPS, earnings momentum, CAGR)                      ║
║  • Financial Health (D/E, interest coverage, liquidity)                ║
║  • Cash Flow Quality (FCF, FCF yield, cash conversion)                 ║
║  • Quality Scores (Piotroski F-Score, Altman Z-Score)                  ║
║  • Shareholder Returns (dividend yield, payout ratio)                  ║
║  • Composite Institutional Score (0-100)                               ║
║                                                                         ║
║  v1.1 Changes:                                                          ║
║  • 154 stocks mapped (NIFTY50 + NEXT50 + MIDCAP)                      ║
║  • Disk caching (JSON) — run weekly, read daily                        ║
║  • Banking-specific scoring (D/E, P/B overrides)                       ║
║  • Per-analyzer error isolation                                         ║
║  • No module-level instantiation                                        ║
║  • yfinance sector fallback for unmapped stocks                        ║
╚══════════════════════════════════════════════════════════════════════════╝

Usage:
    # Weekly (cache fundamentals for all stocks):
    python fundamental_engine.py                    # All 154 stocks
    python fundamental_engine.py --symbols RELIANCE.NS INFY.NS  # Specific stocks
    
    # From other scripts:
    from fundamental_engine import FundamentalEngine
    engine = FundamentalEngine()
    report = engine.analyze("RELIANCE.NS")
    engine.run_weekly_scan()  # Scans all 154 + caches
"""

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass, field
import json
import os
import sys
import time
import warnings
import traceback

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════
#  FULL NSE UNIVERSE — 154 stocks
# ══════════════════════════════════════════════════════════════

NIFTY50 = [
    'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
    'HINDUNILVR.NS', 'SBIN.NS', 'BHARTIARTL.NS', 'BAJFINANCE.NS', 'ITC.NS',
    'KOTAKBANK.NS', 'LT.NS', 'AXISBANK.NS', 'ASIANPAINT.NS', 'MARUTI.NS',
    'SUNPHARMA.NS', 'WIPRO.NS', 'HCLTECH.NS', 'NTPC.NS', 'POWERGRID.NS',
    'TITAN.NS', 'ULTRACEMCO.NS', 'ADANIENT.NS', 'NESTLEIND.NS', 'M&M.NS',
    'BAJAJFINSV.NS', 'DRREDDY.NS', 'CIPLA.NS', 'APOLLOHOSP.NS', 'TATASTEEL.NS',
    'JSWSTEEL.NS', 'ONGC.NS', 'COALINDIA.NS', 'TECHM.NS',
]

NIFTY_NEXT50 = [
    'ADANIPORTS.NS', 'ADANIGREEN.NS', 'AMBUJACEM.NS', 'BANKBARODA.NS',
    'BERGEPAINT.NS', 'BOSCHLTD.NS', 'BRITANNIA.NS', 'CHOLAFIN.NS',
    'COLPAL.NS', 'DABUR.NS', 'DLF.NS', 'EICHERMOT.NS',
    'GAIL.NS', 'GODREJCP.NS', 'GRASIM.NS', 'HAL.NS',
    'HDFCAMC.NS', 'HEROMOTOCO.NS', 'HINDALCO.NS', 'HINDPETRO.NS',
    'ICICIPRULI.NS', 'ICICIGI.NS', 'INDHOTEL.NS', 'INDUSINDBK.NS',
    'IOC.NS', 'IRCTC.NS', 'JINDALSTEL.NS', 'JSWENERGY.NS',
    'LTIM.NS', 'LUPIN.NS', 'MARICO.NS', 'MAXHEALTH.NS',
    'MCDOWELL-N.NS', 'MOTHERSON.NS', 'NAUKRI.NS', 'NHPC.NS',
    'NMDC.NS', 'OBEROIRLTY.NS', 'OFSS.NS', 'PEL.NS',
    'PERSISTENT.NS', 'PIDILITIND.NS', 'PNB.NS', 'POLYCAB.NS',
    'RECLTD.NS', 'SBICARD.NS', 'SBILIFE.NS', 'SHREECEM.NS',
    'SIEMENS.NS', 'TATACONSUM.NS', 'TATAPOWER.NS', 'TATAMOTORS.NS',
    'TORNTPHARM.NS', 'TRENT.NS', 'VEDL.NS', 'ZYDUSLIFE.NS',
]

MIDCAP = [
    'ABB.NS', 'ACC.NS', 'AUROPHARMA.NS', 'BALKRISIND.NS',
    'BANDHANBNK.NS', 'BEL.NS', 'BHEL.NS', 'BIOCON.NS',
    'CANBK.NS', 'CONCOR.NS', 'COFORGE.NS', 'CROMPTON.NS',
    'CUMMINSIND.NS', 'DEEPAKNTR.NS', 'DELHIVERY.NS', 'DIVISLAB.NS',
    'DIXON.NS', 'ESCORTS.NS', 'EXIDEIND.NS', 'FEDERALBNK.NS',
    'FORTIS.NS', 'GLENMARK.NS', 'GMRINFRA.NS', 'GODREJPROP.NS',
    'HAVELLS.NS', 'IDFCFIRSTB.NS', 'IGL.NS', 'INDUSTOWER.NS',
    'IPCA.NS', 'IRFC.NS', 'JUBLFOOD.NS', 'LAURUSLABS.NS',
    'LICHSGFIN.NS', 'LTF.NS', 'LTTS.NS', 'MANAPPURAM.NS',
    'MFSL.NS', 'MGL.NS', 'MPHASIS.NS', 'MUTHOOTFIN.NS',
    'NATIONALUM.NS', 'NAVINFLUOR.NS', 'PAGEIND.NS', 'PETRONET.NS',
    'PIIND.NS', 'PFC.NS', 'PHOENIXLTD.NS', 'PRESTIGE.NS',
    'PVRINOX.NS', 'RAMCOCEM.NS', 'SAIL.NS', 'SOLARINDS.NS',
    'SRF.NS', 'SUNDARMFIN.NS', 'SYNGENE.NS', 'TATACHEM.NS',
    'TATAELXSI.NS', 'TATACOMM.NS', 'THERMAX.NS', 'TORNTPOWER.NS',
    'TVSMOTOR.NS', 'UBL.NS', 'UNIONBANK.NS', 'VOLTAS.NS',
]

FULL_UNIVERSE = list(set(NIFTY50 + NIFTY_NEXT50 + MIDCAP))


# ══════════════════════════════════════════════════════════════
#  SECTOR CLASSIFICATION — All 154 stocks
# ══════════════════════════════════════════════════════════════

SECTOR_MAP = {
    # ── Banking (13) ──
    "HDFCBANK.NS": "Banking", "ICICIBANK.NS": "Banking", "SBIN.NS": "Banking",
    "KOTAKBANK.NS": "Banking", "AXISBANK.NS": "Banking", "INDUSINDBK.NS": "Banking",
    "BANKBARODA.NS": "Banking", "PNB.NS": "Banking", "CANBK.NS": "Banking",
    "FEDERALBNK.NS": "Banking", "IDFCFIRSTB.NS": "Banking", "UNIONBANK.NS": "Banking",
    "BANDHANBNK.NS": "Banking",

    # ── NBFC & Financial Services (12) ──
    "BAJFINANCE.NS": "NBFC", "BAJAJFINSV.NS": "NBFC", "CHOLAFIN.NS": "NBFC",
    "MANAPPURAM.NS": "NBFC", "MUTHOOTFIN.NS": "NBFC", "LICHSGFIN.NS": "NBFC",
    "PEL.NS": "NBFC", "LTF.NS": "NBFC", "MFSL.NS": "NBFC",
    "SUNDARMFIN.NS": "NBFC", "PFC.NS": "NBFC", "RECLTD.NS": "NBFC",

    # ── Insurance & AMC (5) ──
    "SBILIFE.NS": "Insurance", "ICICIPRULI.NS": "Insurance", "ICICIGI.NS": "Insurance",
    "SBICARD.NS": "Insurance", "HDFCAMC.NS": "Insurance",

    # ── IT (12) ──
    "TCS.NS": "IT", "INFY.NS": "IT", "HCLTECH.NS": "IT", "WIPRO.NS": "IT",
    "TECHM.NS": "IT", "LTIM.NS": "IT", "LTTS.NS": "IT", "PERSISTENT.NS": "IT",
    "COFORGE.NS": "IT", "MPHASIS.NS": "IT", "NAUKRI.NS": "IT", "OFSS.NS": "IT",
    "TATAELXSI.NS": "IT", "TATACOMM.NS": "IT",

    # ── Oil, Gas & Energy (10) ──
    "RELIANCE.NS": "Oil_Gas", "ONGC.NS": "Oil_Gas", "IOC.NS": "Oil_Gas",
    "HINDPETRO.NS": "Oil_Gas", "GAIL.NS": "Oil_Gas", "PETRONET.NS": "Oil_Gas",
    "IGL.NS": "Oil_Gas", "MGL.NS": "Oil_Gas",
    "ADANIENT.NS": "Oil_Gas", "ADANIGREEN.NS": "Oil_Gas",

    # ── Power & Utilities (7) ──
    "NTPC.NS": "Power", "POWERGRID.NS": "Power", "TATAPOWER.NS": "Power",
    "JSWENERGY.NS": "Power", "NHPC.NS": "Power", "TORNTPOWER.NS": "Power",
    "IRFC.NS": "Power",

    # ── FMCG (8) ──
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG", "BRITANNIA.NS": "FMCG",
    "NESTLEIND.NS": "FMCG", "DABUR.NS": "FMCG", "COLPAL.NS": "FMCG",
    "GODREJCP.NS": "FMCG", "MARICO.NS": "FMCG",
    "TATACONSUM.NS": "FMCG", "MCDOWELL-N.NS": "FMCG", "UBL.NS": "FMCG",
    "PAGEIND.NS": "FMCG",

    # ── Pharma & Healthcare (12) ──
    "SUNPHARMA.NS": "Pharma", "DRREDDY.NS": "Pharma", "CIPLA.NS": "Pharma",
    "DIVISLAB.NS": "Pharma", "LUPIN.NS": "Pharma", "TORNTPHARM.NS": "Pharma",
    "AUROPHARMA.NS": "Pharma", "BIOCON.NS": "Pharma", "GLENMARK.NS": "Pharma",
    "IPCA.NS": "Pharma", "LAURUSLABS.NS": "Pharma", "ZYDUSLIFE.NS": "Pharma",
    "SYNGENE.NS": "Pharma",
    "APOLLOHOSP.NS": "Healthcare", "MAXHEALTH.NS": "Healthcare", "FORTIS.NS": "Healthcare",

    # ── Auto & Auto Ancillary (8) ──
    "MARUTI.NS": "Auto", "M&M.NS": "Auto", "TATAMOTORS.NS": "Auto",
    "EICHERMOT.NS": "Auto", "HEROMOTOCO.NS": "Auto", "TVSMOTOR.NS": "Auto",
    "MOTHERSON.NS": "Auto", "ESCORTS.NS": "Auto", "BALKRISIND.NS": "Auto",
    "EXIDEIND.NS": "Auto", "BOSCHLTD.NS": "Auto",

    # ── Metals & Mining (8) ──
    "TATASTEEL.NS": "Metals", "JSWSTEEL.NS": "Metals", "HINDALCO.NS": "Metals",
    "VEDL.NS": "Metals", "JINDALSTEL.NS": "Metals", "NMDC.NS": "Metals",
    "SAIL.NS": "Metals", "NATIONALUM.NS": "Metals", "COALINDIA.NS": "Metals",

    # ── Cement (5) ──
    "ULTRACEMCO.NS": "Cement", "GRASIM.NS": "Cement", "SHREECEM.NS": "Cement",
    "AMBUJACEM.NS": "Cement", "ACC.NS": "Cement", "RAMCOCEM.NS": "Cement",

    # ── Infrastructure & Industrials (8) ──
    "LT.NS": "Infrastructure", "ADANIPORTS.NS": "Infrastructure",
    "GMRINFRA.NS": "Infrastructure", "CONCOR.NS": "Infrastructure",
    "SIEMENS.NS": "Infrastructure", "ABB.NS": "Infrastructure",
    "THERMAX.NS": "Infrastructure", "CUMMINSIND.NS": "Infrastructure",
    "BHEL.NS": "Infrastructure",

    # ── Real Estate (4) ──
    "DLF.NS": "RealEstate", "OBEROIRLTY.NS": "RealEstate",
    "GODREJPROP.NS": "RealEstate", "PRESTIGE.NS": "RealEstate",
    "PHOENIXLTD.NS": "RealEstate",

    # ── Consumer Durables & Retail (10) ──
    "TITAN.NS": "Consumer_Durables", "ASIANPAINT.NS": "Consumer_Durables",
    "BERGEPAINT.NS": "Consumer_Durables", "PIDILITIND.NS": "Consumer_Durables",
    "HAVELLS.NS": "Consumer_Durables", "CROMPTON.NS": "Consumer_Durables",
    "VOLTAS.NS": "Consumer_Durables", "POLYCAB.NS": "Consumer_Durables",
    "DIXON.NS": "Consumer_Durables",
    "TRENT.NS": "Retail", "JUBLFOOD.NS": "Retail", "PVRINOX.NS": "Retail",

    # ── Chemicals & Specialty (5) ──
    "SRF.NS": "Chemicals", "PIIND.NS": "Chemicals", "NAVINFLUOR.NS": "Chemicals",
    "DEEPAKNTR.NS": "Chemicals", "TATACHEM.NS": "Chemicals",
    "SOLARINDS.NS": "Chemicals",

    # ── Telecom & Media (3) ──
    "BHARTIARTL.NS": "Telecom", "INDUSTOWER.NS": "Telecom", "INDHOTEL.NS": "Telecom",

    # ── Defence (2) ──
    "HAL.NS": "Defence", "BEL.NS": "Defence",

    # ── Logistics & Travel (2) ──
    "IRCTC.NS": "Logistics", "DELHIVERY.NS": "Logistics",
}

# Sectors where banking-specific scoring applies
BANKING_SECTORS = {"Banking", "NBFC", "Insurance"}

# Sector P/E benchmarks for relative valuation
SECTOR_PE_BENCHMARKS = {
    "Banking": (10, 20), "NBFC": (15, 30), "Insurance": (20, 40),
    "IT": (20, 35), "Oil_Gas": (8, 15), "Power": (10, 18),
    "FMCG": (40, 70), "Pharma": (20, 35), "Healthcare": (25, 50),
    "Auto": (15, 30), "Metals": (6, 15), "Cement": (20, 35),
    "Infrastructure": (15, 30), "RealEstate": (15, 35),
    "Consumer_Durables": (40, 70), "Retail": (40, 80),
    "Chemicals": (20, 40), "Telecom": (20, 50),
    "Defence": (25, 50), "Logistics": (30, 60),
}


# ══════════════════════════════════════════════════════════════
#  DATA CLASSES
# ══════════════════════════════════════════════════════════════

@dataclass
class ValuationMetrics:
    pe_ratio: Optional[float] = None
    pe_ttm: Optional[float] = None
    forward_pe: Optional[float] = None
    pb_ratio: Optional[float] = None
    ps_ratio: Optional[float] = None
    ev_ebitda: Optional[float] = None
    peg_ratio: Optional[float] = None
    ev_revenue: Optional[float] = None
    earnings_yield: Optional[float] = None
    fcf_yield: Optional[float] = None


@dataclass
class ProfitabilityMetrics:
    eps: Optional[float] = None
    eps_diluted: Optional[float] = None
    roe: Optional[float] = None
    roa: Optional[float] = None
    roic: Optional[float] = None
    gross_margin: Optional[float] = None
    operating_margin: Optional[float] = None
    net_margin: Optional[float] = None
    ebitda_margin: Optional[float] = None


@dataclass
class GrowthMetrics:
    revenue_growth_yoy: Optional[float] = None
    revenue_growth_3y_cagr: Optional[float] = None
    eps_growth_yoy: Optional[float] = None
    eps_growth_3y_cagr: Optional[float] = None
    ebitda_growth_yoy: Optional[float] = None
    net_income_growth_yoy: Optional[float] = None
    earnings_momentum: Optional[float] = None


@dataclass
class FinancialHealthMetrics:
    debt_to_equity: Optional[float] = None
    debt_to_assets: Optional[float] = None
    interest_coverage: Optional[float] = None
    current_ratio: Optional[float] = None
    quick_ratio: Optional[float] = None
    cash_ratio: Optional[float] = None
    net_debt_to_ebitda: Optional[float] = None
    equity_multiplier: Optional[float] = None


@dataclass
class CashFlowMetrics:
    operating_cf: Optional[float] = None
    free_cash_flow: Optional[float] = None
    capex: Optional[float] = None
    fcf_to_net_income: Optional[float] = None
    ocf_to_revenue: Optional[float] = None
    capex_to_revenue: Optional[float] = None


@dataclass
class QualityScores:
    piotroski_f_score: Optional[int] = None
    piotroski_components: Dict = field(default_factory=dict)
    altman_z_score: Optional[float] = None
    altman_zone: Optional[str] = None
    accruals_ratio: Optional[float] = None


@dataclass
class DividendMetrics:
    dividend_yield: Optional[float] = None
    payout_ratio: Optional[float] = None
    is_dividend_payer: bool = False


@dataclass
class FundamentalReport:
    symbol: str
    company_name: str = ""
    sector: str = ""
    market_cap: Optional[float] = None
    current_price: Optional[float] = None

    valuation: ValuationMetrics = field(default_factory=ValuationMetrics)
    profitability: ProfitabilityMetrics = field(default_factory=ProfitabilityMetrics)
    growth: GrowthMetrics = field(default_factory=GrowthMetrics)
    health: FinancialHealthMetrics = field(default_factory=FinancialHealthMetrics)
    cash_flow: CashFlowMetrics = field(default_factory=CashFlowMetrics)
    quality: QualityScores = field(default_factory=QualityScores)
    dividends: DividendMetrics = field(default_factory=DividendMetrics)

    composite_score: float = 50.0
    institutional_grade: str = "NEUTRAL"
    score_components: Dict = field(default_factory=dict)

    data_quality: float = 0.0
    timestamp: str = ""
    warnings: List[str] = field(default_factory=list)


# ══════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════

def _get_item(df: pd.DataFrame, labels: list, col_idx: int = 0) -> Optional[float]:
    if df.empty:
        return None
    for label in labels:
        if label in df.index:
            try:
                vals = df.loc[label]
                if isinstance(vals, pd.Series) and len(vals) > col_idx:
                    val = vals.iloc[col_idx]
                    if pd.notna(val):
                        return float(val)
            except Exception:
                continue
    return None


def _get_item_multi(df: pd.DataFrame, labels: list) -> List[Optional[float]]:
    if df.empty:
        return []
    for label in labels:
        if label in df.index:
            try:
                vals = df.loc[label]
                if isinstance(vals, pd.Series):
                    return [float(v) if pd.notna(v) else None for v in vals]
            except Exception:
                continue
    return []


def _safe_div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def _pct_change(new, old):
    if new is None or old is None or old == 0:
        return None
    return ((new - old) / abs(old)) * 100


def _cagr(end, start, years):
    if end is None or start is None or start <= 0 or end <= 0 or years <= 0:
        return None
    return ((end / start) ** (1 / years) - 1) * 100


# ══════════════════════════════════════════════════════════════
#  DATA FETCHER
# ══════════════════════════════════════════════════════════════

class FundamentalDataFetcher:
    def __init__(self):
        self._cache = {}

    def get_ticker_data(self, symbol: str) -> Dict:
        if symbol in self._cache:
            return self._cache[symbol]
        try:
            ticker = yf.Ticker(symbol)
            data = {
                "info": self._safe_get(ticker, "info", {}),
                "balance_sheet": self._safe_get_df(ticker, "balance_sheet"),
                "quarterly_balance_sheet": self._safe_get_df(ticker, "quarterly_balance_sheet"),
                "income_stmt": self._safe_get_df(ticker, "income_stmt"),
                "quarterly_income_stmt": self._safe_get_df(ticker, "quarterly_income_stmt"),
                "cashflow": self._safe_get_df(ticker, "cashflow"),
                "quarterly_cashflow": self._safe_get_df(ticker, "quarterly_cashflow"),
            }
            self._cache[symbol] = data
            return data
        except Exception as e:
            return {"info": {}, "balance_sheet": pd.DataFrame(),
                    "quarterly_balance_sheet": pd.DataFrame(),
                    "income_stmt": pd.DataFrame(),
                    "quarterly_income_stmt": pd.DataFrame(),
                    "cashflow": pd.DataFrame(),
                    "quarterly_cashflow": pd.DataFrame()}

    @staticmethod
    def _safe_get(ticker, attr, default):
        try:
            return getattr(ticker, attr, default)
        except Exception:
            return default

    @staticmethod
    def _safe_get_df(ticker, attr):
        try:
            df = getattr(ticker, attr, pd.DataFrame())
            return df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    def clear_cache(self):
        self._cache.clear()


# ══════════════════════════════════════════════════════════════
#  ANALYZERS (each wrapped in try/except)
# ══════════════════════════════════════════════════════════════

class ValuationAnalyzer:
    @staticmethod
    def analyze(info, income, balance, cashflow, market_cap):
        v = ValuationMetrics()
        try:
            v.pe_ratio = info.get("trailingPE")
            v.pe_ttm = info.get("trailingPE")
            v.forward_pe = info.get("forwardPE")
            v.pb_ratio = info.get("priceToBook")
            v.ps_ratio = info.get("priceToSalesTrailing12Months")
            v.peg_ratio = info.get("pegRatio")

            ev = info.get("enterpriseValue")
            ebitda = _get_item(income, ["EBITDA", "Ebitda", "Normalized EBITDA"])
            v.ev_ebitda = _safe_div(ev, ebitda)

            revenue = _get_item(income, ["Total Revenue", "Operating Revenue", "Revenue"])
            v.ev_revenue = _safe_div(ev, revenue)

            if v.pe_ratio and v.pe_ratio > 0:
                v.earnings_yield = round(1 / v.pe_ratio * 100, 2)

            fcf = _get_item(cashflow, ["Free Cash Flow"])
            if fcf is None:
                ocf = _get_item(cashflow, ["Operating Cash Flow",
                                            "Cash Flow From Continuing Operating Activities"])
                capex = _get_item(cashflow, ["Capital Expenditure", "Capital Expenditures"])
                if ocf is not None and capex is not None:
                    fcf = ocf + capex
            if fcf is not None and market_cap and market_cap > 0:
                v.fcf_yield = round(fcf / market_cap * 100, 2)
        except Exception:
            pass
        return v


class ProfitabilityAnalyzer:
    @staticmethod
    def analyze(info, income, balance):
        p = ProfitabilityMetrics()
        try:
            p.eps = info.get("trailingEps")
            p.eps_diluted = info.get("trailingEps")

            revenue = _get_item(income, ["Total Revenue", "Operating Revenue", "Revenue"])
            gross_profit = _get_item(income, ["Gross Profit"])
            operating_income = _get_item(income, ["Operating Income"])
            ebitda = _get_item(income, ["EBITDA", "Ebitda", "Normalized EBITDA"])
            net_income = _get_item(income, ["Net Income", "Net Income Common Stockholders",
                                             "Net Income From Continuing Operations"])

            total_equity = _get_item(balance, ["Stockholders Equity",
                                                "Total Equity Gross Minority Interest",
                                                "Common Stock Equity"])
            total_assets = _get_item(balance, ["Total Assets"])
            total_debt = _get_item(balance, ["Total Debt",
                                              "Long Term Debt And Capital Lease Obligation"])
            cash = _get_item(balance, ["Cash And Cash Equivalents",
                                        "Cash Cash Equivalents And Short Term Investments"])

            p.roe = _safe_div(net_income, total_equity)
            if p.roe is not None:
                p.roe = round(p.roe * 100, 2)

            p.roa = _safe_div(net_income, total_assets)
            if p.roa is not None:
                p.roa = round(p.roa * 100, 2)

            tax_expense = _get_item(income, ["Tax Provision", "Income Tax Expense"])
            pretax_income = _get_item(income, ["Pretax Income"])
            tax_rate = _safe_div(tax_expense, pretax_income) if tax_expense and pretax_income else 0.25
            if tax_rate is not None and operating_income is not None:
                nopat = operating_income * (1 - min(tax_rate, 0.5))
                invested_capital = (total_equity or 0) + (total_debt or 0) - (cash or 0)
                if invested_capital > 0:
                    p.roic = round(nopat / invested_capital * 100, 2)

            p.gross_margin = _safe_div(gross_profit, revenue)
            if p.gross_margin is not None:
                p.gross_margin = round(p.gross_margin * 100, 2)
            p.operating_margin = _safe_div(operating_income, revenue)
            if p.operating_margin is not None:
                p.operating_margin = round(p.operating_margin * 100, 2)
            p.net_margin = _safe_div(net_income, revenue)
            if p.net_margin is not None:
                p.net_margin = round(p.net_margin * 100, 2)
            p.ebitda_margin = _safe_div(ebitda, revenue)
            if p.ebitda_margin is not None:
                p.ebitda_margin = round(p.ebitda_margin * 100, 2)
        except Exception:
            pass
        return p


class GrowthAnalyzer:
    @staticmethod
    def analyze(income, info):
        g = GrowthMetrics()
        try:
            revenues = _get_item_multi(income, ["Total Revenue", "Operating Revenue", "Revenue"])
            if len(revenues) >= 2 and revenues[0] is not None and revenues[1] is not None:
                g.revenue_growth_yoy = _pct_change(revenues[0], revenues[1])
            if len(revenues) >= 4 and revenues[0] is not None and revenues[3] is not None:
                g.revenue_growth_3y_cagr = _cagr(revenues[0], revenues[3], 3)

            net_incomes = _get_item_multi(income, ["Net Income", "Net Income Common Stockholders"])
            if len(net_incomes) >= 2 and net_incomes[0] is not None and net_incomes[1] is not None:
                g.net_income_growth_yoy = _pct_change(net_incomes[0], net_incomes[1])

            ebitdas = _get_item_multi(income, ["EBITDA", "Ebitda", "Normalized EBITDA"])
            if len(ebitdas) >= 2 and ebitdas[0] is not None and ebitdas[1] is not None:
                g.ebitda_growth_yoy = _pct_change(ebitdas[0], ebitdas[1])

            earnings_growth = info.get("earningsGrowth")
            if earnings_growth is not None:
                g.eps_growth_yoy = round(earnings_growth * 100, 2)

            eps_current = info.get("trailingEps")
            eps_forward = info.get("forwardEps")
            if eps_current and eps_forward and eps_current > 0:
                g.earnings_momentum = round((eps_forward / eps_current - 1) * 100, 2)
        except Exception:
            pass
        return g


class FinancialHealthAnalyzer:
    @staticmethod
    def analyze(balance, income):
        h = FinancialHealthMetrics()
        try:
            total_debt = _get_item(balance, ["Total Debt",
                                              "Long Term Debt And Capital Lease Obligation"])
            total_equity = _get_item(balance, ["Stockholders Equity",
                                                "Total Equity Gross Minority Interest"])
            total_assets = _get_item(balance, ["Total Assets"])
            current_assets = _get_item(balance, ["Current Assets"])
            current_liabilities = _get_item(balance, ["Current Liabilities"])
            inventory = _get_item(balance, ["Inventory"])
            cash = _get_item(balance, ["Cash And Cash Equivalents",
                                        "Cash Cash Equivalents And Short Term Investments"])
            ebit = _get_item(income, ["EBIT", "Operating Income"])
            interest_expense = _get_item(income, ["Interest Expense",
                                                    "Interest Expense Non Operating"])
            ebitda = _get_item(income, ["EBITDA", "Ebitda"])

            h.debt_to_equity = _safe_div(total_debt, total_equity)
            if h.debt_to_equity is not None:
                h.debt_to_equity = round(h.debt_to_equity, 2)
            h.debt_to_assets = _safe_div(total_debt, total_assets)
            if h.debt_to_assets is not None:
                h.debt_to_assets = round(h.debt_to_assets, 2)
            if interest_expense and interest_expense != 0:
                h.interest_coverage = _safe_div(ebit, abs(interest_expense))
                if h.interest_coverage is not None:
                    h.interest_coverage = round(h.interest_coverage, 2)
            h.current_ratio = _safe_div(current_assets, current_liabilities)
            if h.current_ratio is not None:
                h.current_ratio = round(h.current_ratio, 2)
            if current_assets is not None and current_liabilities and current_liabilities > 0:
                inv = inventory if inventory else 0
                h.quick_ratio = round((current_assets - inv) / current_liabilities, 2)
            h.cash_ratio = _safe_div(cash, current_liabilities)
            if h.cash_ratio is not None:
                h.cash_ratio = round(h.cash_ratio, 2)
            if total_debt is not None and cash is not None and ebitda and ebitda > 0:
                h.net_debt_to_ebitda = round((total_debt - cash) / ebitda, 2)
            h.equity_multiplier = _safe_div(total_assets, total_equity)
            if h.equity_multiplier is not None:
                h.equity_multiplier = round(h.equity_multiplier, 2)
        except Exception:
            pass
        return h


class CashFlowAnalyzer:
    @staticmethod
    def analyze(cashflow, income):
        cf = CashFlowMetrics()
        try:
            cf.operating_cf = _get_item(cashflow, [
                "Operating Cash Flow", "Cash Flow From Continuing Operating Activities"])
            cf.capex = _get_item(cashflow, ["Capital Expenditure", "Capital Expenditures"])
            cf.free_cash_flow = _get_item(cashflow, ["Free Cash Flow"])
            if cf.free_cash_flow is None and cf.operating_cf is not None and cf.capex is not None:
                cf.free_cash_flow = cf.operating_cf + cf.capex

            net_income = _get_item(income, ["Net Income", "Net Income Common Stockholders"])
            cf.fcf_to_net_income = _safe_div(cf.free_cash_flow, net_income)
            if cf.fcf_to_net_income is not None:
                cf.fcf_to_net_income = round(cf.fcf_to_net_income, 2)

            revenue = _get_item(income, ["Total Revenue", "Operating Revenue", "Revenue"])
            cf.ocf_to_revenue = _safe_div(cf.operating_cf, revenue)
            if cf.ocf_to_revenue is not None:
                cf.ocf_to_revenue = round(cf.ocf_to_revenue * 100, 2)
            if cf.capex is not None and revenue and revenue > 0:
                cf.capex_to_revenue = round(abs(cf.capex) / revenue * 100, 2)
        except Exception:
            pass
        return cf


class QualityAnalyzer:
    @staticmethod
    def compute_piotroski(income, balance, cashflow):
        components = {}
        score = 0
        try:
            ni_curr = _get_item(income, ["Net Income", "Net Income Common Stockholders"], 0)
            if ni_curr is not None and ni_curr > 0:
                score += 1; components["positive_net_income"] = True
            else:
                components["positive_net_income"] = False

            ocf = _get_item(cashflow, ["Operating Cash Flow",
                                        "Cash Flow From Continuing Operating Activities"], 0)
            if ocf is not None and ocf > 0:
                score += 1; components["positive_ocf"] = True
            else:
                components["positive_ocf"] = False

            total_assets_curr = _get_item(balance, ["Total Assets"], 0)
            total_assets_prev = _get_item(balance, ["Total Assets"], 1)
            ni_prev = _get_item(income, ["Net Income", "Net Income Common Stockholders"], 1)
            roa_curr = _safe_div(ni_curr, total_assets_curr)
            roa_prev = _safe_div(ni_prev, total_assets_prev)
            if roa_curr is not None and roa_prev is not None and roa_curr > roa_prev:
                score += 1; components["improving_roa"] = True
            else:
                components["improving_roa"] = False

            if ocf is not None and ni_curr is not None and ocf > ni_curr:
                score += 1; components["earnings_quality"] = True
            else:
                components["earnings_quality"] = False

            debt_curr = _get_item(balance, ["Total Debt", "Long Term Debt"], 0)
            debt_prev = _get_item(balance, ["Total Debt", "Long Term Debt"], 1)
            dr_curr = _safe_div(debt_curr, total_assets_curr)
            dr_prev = _safe_div(debt_prev, total_assets_prev)
            if dr_curr is not None and dr_prev is not None and dr_curr < dr_prev:
                score += 1; components["decreasing_leverage"] = True
            else:
                components["decreasing_leverage"] = False

            ca_curr = _get_item(balance, ["Current Assets"], 0)
            cl_curr = _get_item(balance, ["Current Liabilities"], 0)
            ca_prev = _get_item(balance, ["Current Assets"], 1)
            cl_prev = _get_item(balance, ["Current Liabilities"], 1)
            cr_curr = _safe_div(ca_curr, cl_curr)
            cr_prev = _safe_div(ca_prev, cl_prev)
            if cr_curr is not None and cr_prev is not None and cr_curr > cr_prev:
                score += 1; components["improving_liquidity"] = True
            else:
                components["improving_liquidity"] = False

            shares_curr = _get_item(balance, ["Share Issued", "Ordinary Shares Number"], 0)
            shares_prev = _get_item(balance, ["Share Issued", "Ordinary Shares Number"], 1)
            if shares_curr is not None and shares_prev is not None and shares_curr <= shares_prev:
                score += 1; components["no_dilution"] = True
            else:
                components["no_dilution"] = False

            gp_curr = _get_item(income, ["Gross Profit"], 0)
            rev_curr = _get_item(income, ["Total Revenue", "Revenue"], 0)
            gp_prev = _get_item(income, ["Gross Profit"], 1)
            rev_prev = _get_item(income, ["Total Revenue", "Revenue"], 1)
            gm_curr = _safe_div(gp_curr, rev_curr)
            gm_prev = _safe_div(gp_prev, rev_prev)
            if gm_curr is not None and gm_prev is not None and gm_curr > gm_prev:
                score += 1; components["improving_gross_margin"] = True
            else:
                components["improving_gross_margin"] = False

            at_curr = _safe_div(rev_curr, total_assets_curr)
            at_prev = _safe_div(rev_prev, total_assets_prev)
            if at_curr is not None and at_prev is not None and at_curr > at_prev:
                score += 1; components["improving_asset_turnover"] = True
            else:
                components["improving_asset_turnover"] = False
        except Exception:
            pass
        return score, components

    @staticmethod
    def compute_altman_z(income, balance, market_cap):
        try:
            total_assets = _get_item(balance, ["Total Assets"])
            if total_assets is None or total_assets == 0:
                return None, None
            ca = _get_item(balance, ["Current Assets"])
            cl = _get_item(balance, ["Current Liabilities"])
            if ca is not None and cl is not None:
                x1 = (ca - cl) / total_assets
            else:
                return None, None
            re = _get_item(balance, ["Retained Earnings"])
            x2 = (re / total_assets) if re is not None else 0
            ebit = _get_item(income, ["EBIT", "Operating Income"])
            x3 = (ebit / total_assets) if ebit is not None else 0
            total_liabilities = _get_item(balance, ["Total Liabilities Net Minority Interest",
                                                      "Total Liabilities"])
            x4 = (market_cap / total_liabilities) if market_cap and total_liabilities and total_liabilities > 0 else 0
            z = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * x4
            zone = "SAFE" if z > 2.6 else ("GREY" if z > 1.1 else "DISTRESS")
            return round(z, 2), zone
        except Exception:
            return None, None

    @staticmethod
    def compute_accruals(income, cashflow, balance):
        try:
            ni = _get_item(income, ["Net Income", "Net Income Common Stockholders"])
            ocf = _get_item(cashflow, ["Operating Cash Flow",
                                        "Cash Flow From Continuing Operating Activities"])
            ta = _get_item(balance, ["Total Assets"])
            if ni is not None and ocf is not None and ta and ta > 0:
                return round((ni - ocf) / ta, 4)
        except Exception:
            pass
        return None

    @staticmethod
    def analyze(income, balance, cashflow, market_cap):
        q = QualityScores()
        q.piotroski_f_score, q.piotroski_components = QualityAnalyzer.compute_piotroski(
            income, balance, cashflow)
        q.altman_z_score, q.altman_zone = QualityAnalyzer.compute_altman_z(
            income, balance, market_cap)
        q.accruals_ratio = QualityAnalyzer.compute_accruals(income, cashflow, balance)
        return q


class DividendAnalyzer:
    @staticmethod
    def analyze(info, income):
        d = DividendMetrics()
        try:
            div_rate = info.get("dividendRate")
            price = info.get("currentPrice", info.get("regularMarketPrice"))
            raw_yield = info.get("dividendYield")
            if div_rate and price and price > 0:
                d.dividend_yield = round(div_rate / price * 100, 2)
            elif raw_yield is not None:
                val = raw_yield * 100 if raw_yield < 1 else raw_yield
                d.dividend_yield = round(val, 2) if val < 25 else round(raw_yield, 2)
            d.is_dividend_payer = d.dividend_yield is not None and d.dividend_yield > 0
            d.payout_ratio = info.get("payoutRatio")
            if d.payout_ratio is not None:
                d.payout_ratio = round(d.payout_ratio * 100 if d.payout_ratio < 1 else d.payout_ratio, 2)
        except Exception:
            pass
        return d


# ══════════════════════════════════════════════════════════════
#  INSTITUTIONAL SCORER (with banking overrides)
# ══════════════════════════════════════════════════════════════

class InstitutionalScorer:
    """
    Weights:
      Valuation:     20%   Profitability: 20%   Growth:    15%
      Health:        15%   Cash Flow:     15%   Quality:   10%
      Dividends:      5%
    
    Banking override: D/E, current ratio ignored; P/B weighted higher.
    """

    WEIGHTS = {
        "valuation": 0.20, "profitability": 0.20, "growth": 0.15,
        "health": 0.15, "cash_flow": 0.15, "quality": 0.10, "dividends": 0.05,
    }

    # Banking: health weight redistributed to valuation + profitability
    WEIGHTS_BANKING = {
        "valuation": 0.25, "profitability": 0.25, "growth": 0.15,
        "health": 0.05, "cash_flow": 0.15, "quality": 0.10, "dividends": 0.05,
    }

    @staticmethod
    def _score_valuation(v, sector, is_banking=False):
        scores = []
        if v.pe_ratio is not None and v.pe_ratio > 0:
            pe_low, pe_high = SECTOR_PE_BENCHMARKS.get(sector, (15, 30))
            if v.pe_ratio < pe_low:
                scores.append(85)
            elif v.pe_ratio < pe_high:
                scores.append(60)
            else:
                scores.append(max(20, 100 - v.pe_ratio))

        if v.pb_ratio is not None:
            if is_banking:
                # Banking: P/B < 1.5 is undervalued, 1.5-3 fair, > 3 expensive
                if v.pb_ratio < 1.0:
                    scores.append(90)
                elif v.pb_ratio < 1.5:
                    scores.append(80)
                elif v.pb_ratio < 2.5:
                    scores.append(65)
                elif v.pb_ratio < 4.0:
                    scores.append(45)
                else:
                    scores.append(25)
            else:
                if v.pb_ratio < 1: scores.append(90)
                elif v.pb_ratio < 3: scores.append(70)
                elif v.pb_ratio < 5: scores.append(50)
                else: scores.append(30)

        if v.ev_ebitda is not None and v.ev_ebitda > 0:
            if v.ev_ebitda < 8: scores.append(85)
            elif v.ev_ebitda < 15: scores.append(60)
            elif v.ev_ebitda < 25: scores.append(40)
            else: scores.append(20)

        if v.peg_ratio is not None and v.peg_ratio > 0:
            if v.peg_ratio < 1: scores.append(90)
            elif v.peg_ratio < 1.5: scores.append(70)
            elif v.peg_ratio < 2: scores.append(50)
            else: scores.append(30)

        if v.fcf_yield is not None:
            if v.fcf_yield > 8: scores.append(90)
            elif v.fcf_yield > 4: scores.append(70)
            elif v.fcf_yield > 0: scores.append(50)
            else: scores.append(20)

        return np.mean(scores) if scores else 50

    @staticmethod
    def _score_profitability(p):
        scores = []
        if p.roe is not None:
            if p.roe > 20: scores.append(90)
            elif p.roe > 15: scores.append(75)
            elif p.roe > 10: scores.append(60)
            elif p.roe > 0: scores.append(40)
            else: scores.append(15)
        if p.roa is not None:
            if p.roa > 10: scores.append(85)
            elif p.roa > 5: scores.append(70)
            elif p.roa > 0: scores.append(50)
            else: scores.append(20)
        if p.roic is not None:
            if p.roic > 20: scores.append(90)
            elif p.roic > 15: scores.append(75)
            elif p.roic > 10: scores.append(60)
            else: scores.append(40)
        if p.operating_margin is not None:
            if p.operating_margin > 25: scores.append(90)
            elif p.operating_margin > 15: scores.append(70)
            elif p.operating_margin > 5: scores.append(50)
            else: scores.append(25)
        if p.net_margin is not None:
            if p.net_margin > 20: scores.append(85)
            elif p.net_margin > 10: scores.append(70)
            elif p.net_margin > 5: scores.append(55)
            elif p.net_margin > 0: scores.append(40)
            else: scores.append(15)
        return np.mean(scores) if scores else 50

    @staticmethod
    def _score_growth(g):
        scores = []
        if g.revenue_growth_yoy is not None:
            if g.revenue_growth_yoy > 25: scores.append(90)
            elif g.revenue_growth_yoy > 15: scores.append(75)
            elif g.revenue_growth_yoy > 5: scores.append(60)
            elif g.revenue_growth_yoy > 0: scores.append(45)
            else: scores.append(20)
        if g.eps_growth_yoy is not None:
            if g.eps_growth_yoy > 30: scores.append(90)
            elif g.eps_growth_yoy > 15: scores.append(75)
            elif g.eps_growth_yoy > 0: scores.append(55)
            else: scores.append(25)
        if g.earnings_momentum is not None:
            if g.earnings_momentum > 15: scores.append(85)
            elif g.earnings_momentum > 5: scores.append(70)
            elif g.earnings_momentum > 0: scores.append(55)
            else: scores.append(30)
        return np.mean(scores) if scores else 50

    @staticmethod
    def _score_health(h, is_banking=False):
        scores = []
        if is_banking:
            # For banks: only check NPA proxy (equity multiplier) and basic solvency
            if h.equity_multiplier is not None:
                # Banks typically 8-15x, lower is more conservative
                if h.equity_multiplier < 10: scores.append(80)
                elif h.equity_multiplier < 15: scores.append(60)
                else: scores.append(35)
            # Skip D/E and current ratio for banks — meaningless
            return np.mean(scores) if scores else 55

        if h.debt_to_equity is not None:
            if h.debt_to_equity < 0.3: scores.append(90)
            elif h.debt_to_equity < 0.5: scores.append(75)
            elif h.debt_to_equity < 1.0: scores.append(60)
            elif h.debt_to_equity < 2.0: scores.append(40)
            else: scores.append(20)
        if h.interest_coverage is not None:
            if h.interest_coverage > 10: scores.append(90)
            elif h.interest_coverage > 5: scores.append(75)
            elif h.interest_coverage > 2: scores.append(55)
            else: scores.append(25)
        if h.current_ratio is not None:
            if 1.5 <= h.current_ratio <= 3: scores.append(80)
            elif h.current_ratio > 1.0: scores.append(60)
            else: scores.append(25)
        if h.net_debt_to_ebitda is not None:
            if h.net_debt_to_ebitda < 1: scores.append(90)
            elif h.net_debt_to_ebitda < 2: scores.append(75)
            elif h.net_debt_to_ebitda < 4: scores.append(50)
            else: scores.append(20)
        return np.mean(scores) if scores else 50

    @staticmethod
    def _score_cashflow(cf):
        scores = []
        if cf.free_cash_flow is not None:
            scores.append(80 if cf.free_cash_flow > 0 else 25)
        if cf.fcf_to_net_income is not None:
            if cf.fcf_to_net_income > 1.2: scores.append(90)
            elif cf.fcf_to_net_income > 0.8: scores.append(70)
            elif cf.fcf_to_net_income > 0: scores.append(50)
            else: scores.append(20)
        if cf.ocf_to_revenue is not None:
            if cf.ocf_to_revenue > 20: scores.append(85)
            elif cf.ocf_to_revenue > 10: scores.append(70)
            elif cf.ocf_to_revenue > 0: scores.append(50)
            else: scores.append(25)
        return np.mean(scores) if scores else 50

    @staticmethod
    def _score_quality(q):
        scores = []
        if q.piotroski_f_score is not None:
            scores.append(min(100, q.piotroski_f_score / 9 * 100))
        if q.altman_z_score is not None:
            if q.altman_zone == "SAFE": scores.append(85)
            elif q.altman_zone == "GREY": scores.append(50)
            else: scores.append(15)
        if q.accruals_ratio is not None:
            abs_accruals = abs(q.accruals_ratio)
            if abs_accruals < 0.05: scores.append(85)
            elif abs_accruals < 0.10: scores.append(65)
            else: scores.append(35)
        return np.mean(scores) if scores else 50

    @staticmethod
    def _score_dividends(d):
        if not d.is_dividend_payer:
            return 40
        scores = []
        if d.dividend_yield is not None:
            if 2 <= d.dividend_yield <= 6: scores.append(80)
            elif d.dividend_yield > 0: scores.append(60)
        if d.payout_ratio is not None:
            if 20 <= d.payout_ratio <= 60: scores.append(80)
            elif d.payout_ratio < 20: scores.append(60)
            else: scores.append(35)
        return np.mean(scores) if scores else 50

    def compute_composite(self, report):
        is_banking = report.sector in BANKING_SECTORS
        weights = self.WEIGHTS_BANKING if is_banking else self.WEIGHTS

        component_scores = {
            "valuation": self._score_valuation(report.valuation, report.sector, is_banking),
            "profitability": self._score_profitability(report.profitability),
            "growth": self._score_growth(report.growth),
            "health": self._score_health(report.health, is_banking),
            "cash_flow": self._score_cashflow(report.cash_flow),
            "quality": self._score_quality(report.quality),
            "dividends": self._score_dividends(report.dividends),
        }

        composite = sum(component_scores[k] * weights[k] for k in weights)
        composite = round(composite, 1)

        if composite >= 80: grade = "STRONG_BUY"
        elif composite >= 65: grade = "BUY"
        elif composite >= 45: grade = "NEUTRAL"
        elif composite >= 30: grade = "SELL"
        else: grade = "STRONG_SELL"

        return composite, grade, {k: round(v, 1) for k, v in component_scores.items()}


# ══════════════════════════════════════════════════════════════
#  MAIN ENGINE
# ══════════════════════════════════════════════════════════════

class FundamentalEngine:
    """
    Main entry point. Analyzes stocks and caches results.
    
    Usage:
        engine = FundamentalEngine()
        report = engine.analyze("RELIANCE.NS")
        engine.run_weekly_scan()  # All 154 stocks → cache
    """

    CACHE_FILE = "data_cache/fundamentals.json"

    def __init__(self, verbose=True):
        self.fetcher = FundamentalDataFetcher()
        self.scorer = InstitutionalScorer()
        self.verbose = verbose
        if verbose:
            print(f"[FundamentalEngine v1.1] {len(FULL_UNIVERSE)} stocks | "
                  f"{len(SECTOR_MAP)} sector mappings")

    def analyze(self, symbol: str) -> FundamentalReport:
        report = FundamentalReport(symbol=symbol, timestamp=datetime.now().isoformat())
        try:
            data = self.fetcher.get_ticker_data(symbol)
            info = data["info"]
            income = data["income_stmt"]
            balance = data["balance_sheet"]
            cashflow = data["cashflow"]

            report.company_name = info.get("shortName", info.get("longName", symbol))
            # Sector: use our map first, fallback to yfinance
            report.sector = SECTOR_MAP.get(symbol, info.get("sector", "Unknown"))
            report.market_cap = info.get("marketCap")
            report.current_price = info.get("currentPrice", info.get("regularMarketPrice"))

            report.valuation = ValuationAnalyzer.analyze(info, income, balance, cashflow, report.market_cap)
            report.profitability = ProfitabilityAnalyzer.analyze(info, income, balance)
            report.growth = GrowthAnalyzer.analyze(income, info)
            report.health = FinancialHealthAnalyzer.analyze(balance, income)
            report.cash_flow = CashFlowAnalyzer.analyze(cashflow, income)
            report.quality = QualityAnalyzer.analyze(income, balance, cashflow, report.market_cap)
            report.dividends = DividendAnalyzer.analyze(info, income)

            report.composite_score, report.institutional_grade, report.score_components = \
                self.scorer.compute_composite(report)

            # Data quality
            total_fields = 0; non_null = 0
            for section in [report.valuation, report.profitability, report.growth,
                            report.health, report.cash_flow, report.dividends]:
                for k, v in section.__dict__.items():
                    if not k.startswith("_"):
                        total_fields += 1
                        if v is not None and v is not False:
                            non_null += 1
            report.data_quality = round(non_null / max(total_fields, 1) * 100, 1)

        except Exception as e:
            report.warnings.append(f"Analysis error: {str(e)}")
            if self.verbose:
                traceback.print_exc()

        return report

    def to_dict(self, report: FundamentalReport) -> Dict:
        return {
            "symbol": report.symbol,
            "company_name": report.company_name,
            "sector": report.sector,
            "market_cap": report.market_cap,
            "current_price": report.current_price,
            "composite_score": report.composite_score,
            "institutional_grade": report.institutional_grade,
            "score_components": report.score_components,
            "data_quality_pct": report.data_quality,
            "valuation": {
                "pe_ratio": report.valuation.pe_ratio,
                "forward_pe": report.valuation.forward_pe,
                "pb_ratio": report.valuation.pb_ratio,
                "ps_ratio": report.valuation.ps_ratio,
                "ev_ebitda": report.valuation.ev_ebitda,
                "peg_ratio": report.valuation.peg_ratio,
                "earnings_yield": report.valuation.earnings_yield,
                "fcf_yield": report.valuation.fcf_yield,
            },
            "profitability": {
                "eps": report.profitability.eps,
                "roe_pct": report.profitability.roe,
                "roa_pct": report.profitability.roa,
                "roic_pct": report.profitability.roic,
                "gross_margin_pct": report.profitability.gross_margin,
                "operating_margin_pct": report.profitability.operating_margin,
                "net_margin_pct": report.profitability.net_margin,
            },
            "growth": {
                "revenue_growth_yoy_pct": report.growth.revenue_growth_yoy,
                "revenue_cagr_3y_pct": report.growth.revenue_growth_3y_cagr,
                "eps_growth_yoy_pct": report.growth.eps_growth_yoy,
                "net_income_growth_yoy_pct": report.growth.net_income_growth_yoy,
                "earnings_momentum_pct": report.growth.earnings_momentum,
            },
            "financial_health": {
                "debt_to_equity": report.health.debt_to_equity,
                "interest_coverage": report.health.interest_coverage,
                "current_ratio": report.health.current_ratio,
                "net_debt_to_ebitda": report.health.net_debt_to_ebitda,
            },
            "cash_flow": {
                "free_cash_flow": report.cash_flow.free_cash_flow,
                "fcf_to_net_income": report.cash_flow.fcf_to_net_income,
                "ocf_to_revenue_pct": report.cash_flow.ocf_to_revenue,
            },
            "quality_scores": {
                "piotroski_f_score": report.quality.piotroski_f_score,
                "altman_z_score": report.quality.altman_z_score,
                "altman_zone": report.quality.altman_zone,
                "accruals_ratio": report.quality.accruals_ratio,
            },
            "dividends": {
                "dividend_yield_pct": report.dividends.dividend_yield,
                "payout_ratio_pct": report.dividends.payout_ratio,
                "is_dividend_payer": report.dividends.is_dividend_payer,
            },
            "warnings": report.warnings,
            "timestamp": report.timestamp,
        }

    # ── WEEKLY SCAN + DISK CACHE ──

    def run_weekly_scan(self, symbols=None, cache_path=None):
        """
        Scan all stocks and cache results to JSON.
        Called by weekly_retrain_v2.py after model training.
        """
        if symbols is None:
            symbols = FULL_UNIVERSE
        if cache_path is None:
            cache_path = self.CACHE_FILE

        print(f"\n{'='*70}")
        print(f"  FUNDAMENTAL SCAN — {len(symbols)} stocks")
        print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"{'='*70}")

        results = {}
        success = 0; failed = 0
        start_time = time.time()

        for i, sym in enumerate(symbols):
            try:
                report = self.analyze(sym)
                results[sym] = self.to_dict(report)
                success += 1

                grade_icon = {"STRONG_BUY": "🟢", "BUY": "🟢", "NEUTRAL": "🟡",
                              "SELL": "🔴", "STRONG_SELL": "🔴"}.get(report.institutional_grade, "⚪")

                if self.verbose:
                    print(f"  {i+1:3d}/{len(symbols)} {grade_icon} {sym:20s} "
                          f"Score={report.composite_score:5.1f} "
                          f"Grade={report.institutional_grade:12s} "
                          f"P/E={report.valuation.pe_ratio or 'N/A':>6} "
                          f"Piotroski={report.quality.piotroski_f_score or 'N/A'}/9")
            except Exception as e:
                failed += 1
                if self.verbose:
                    print(f"  {i+1:3d}/{len(symbols)} ❌ {sym}: {e}")

            # Rate limit: yfinance doesn't like rapid fire
            if (i + 1) % 10 == 0:
                time.sleep(1)

        elapsed = time.time() - start_time

        # Save to disk
        os.makedirs(os.path.dirname(cache_path) if os.path.dirname(cache_path) else '.', exist_ok=True)
        cache_data = {
            "scan_date": datetime.now().isoformat(),
            "total_stocks": len(symbols),
            "success": success,
            "failed": failed,
            "elapsed_sec": round(elapsed, 1),
            "stocks": results,
        }
        with open(cache_path, 'w') as f:
            json.dump(cache_data, f, indent=2, default=str)

        # Summary
        grades = {}
        for r in results.values():
            g = r["institutional_grade"]
            grades[g] = grades.get(g, 0) + 1

        print(f"\n{'─'*70}")
        print(f"  ✅ Scanned {success}/{len(symbols)} stocks in {elapsed:.0f}s")
        print(f"  💾 Cached to {cache_path}")
        print(f"\n  Grade Distribution:")
        for grade in ["STRONG_BUY", "BUY", "NEUTRAL", "SELL", "STRONG_SELL"]:
            count = grades.get(grade, 0)
            bar = "█" * count + "░" * (max(0, 30 - count))
            print(f"    {grade:12s} {bar} {count}")

        # Top 10
        ranked = sorted(results.values(), key=lambda x: x["composite_score"], reverse=True)
        print(f"\n  Top 10 by Composite Score:")
        print(f"  {'Rank':>4s} {'Symbol':20s} {'Score':>6s} {'Grade':12s} {'P/E':>6s} {'ROE':>7s} {'Piotroski':>9s}")
        print(f"  {'─'*70}")
        for i, r in enumerate(ranked[:10], 1):
            pe = r['valuation']['pe_ratio']
            roe = r['profitability']['roe_pct']
            pio = r['quality_scores']['piotroski_f_score']
            print(f"  {i:4d} {r['symbol']:20s} {r['composite_score']:6.1f} "
                  f"{r['institutional_grade']:12s} "
                  f"{pe if pe else 'N/A':>6} "
                  f"{f'{roe:.1f}%' if roe else 'N/A':>7s} "
                  f"{f'{pio}/9' if pio else 'N/A':>9s}")

        # Bottom 5
        print(f"\n  Bottom 5 (potential avoids):")
        for i, r in enumerate(ranked[-5:], 1):
            print(f"  {i:4d} {r['symbol']:20s} {r['composite_score']:6.1f} "
                  f"{r['institutional_grade']:12s}")

        return results

    @staticmethod
    def load_cached_scores(cache_path=None):
        """
        Load cached fundamentals for daily_signals_v2.
        Returns dict: {symbol: {score, grade, key_metrics}}
        """
        if cache_path is None:
            cache_path = FundamentalEngine.CACHE_FILE
        if not os.path.exists(cache_path):
            return None

        try:
            with open(cache_path) as f:
                data = json.load(f)

            # Check freshness (warn if > 10 days old)
            scan_date = datetime.fromisoformat(data["scan_date"])
            age_days = (datetime.now() - scan_date).days

            scores = {}
            for sym, r in data["stocks"].items():
                scores[sym] = {
                    "score": r["composite_score"],
                    "grade": r["institutional_grade"],
                    "pe": r["valuation"]["pe_ratio"],
                    "pb": r["valuation"]["pb_ratio"],
                    "roe": r["profitability"]["roe_pct"],
                    "piotroski": r["quality_scores"]["piotroski_f_score"],
                    "altman_zone": r["quality_scores"]["altman_zone"],
                    "fcf_yield": r["valuation"]["fcf_yield"],
                    "debt_to_equity": r["financial_health"]["debt_to_equity"],
                }

            return {"scores": scores, "scan_date": str(scan_date.date()),
                    "age_days": age_days, "total": len(scores)}
        except Exception:
            return None

    def screen(self, symbols=None, min_score=65, min_piotroski=6, max_debt_equity=1.0):
        """Institutional stock screener."""
        if symbols is None:
            symbols = FULL_UNIVERSE
        reports = []
        for sym in symbols:
            try:
                report = self.analyze(sym)
                if report.composite_score < min_score:
                    continue
                if report.quality.piotroski_f_score is not None and report.quality.piotroski_f_score < min_piotroski:
                    continue
                if report.health.debt_to_equity is not None and report.health.debt_to_equity > max_debt_equity:
                    if report.sector not in BANKING_SECTORS:  # Skip D/E check for banks
                        continue
                reports.append(report)
            except Exception:
                pass
        reports.sort(key=lambda r: r.composite_score, reverse=True)
        return reports


# ══════════════════════════════════════════════════════════════
#  STANDALONE — Run weekly scan
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Parse args
    if '--symbols' in sys.argv:
        idx = sys.argv.index('--symbols')
        symbols = sys.argv[idx+1:]
    else:
        symbols = FULL_UNIVERSE

    engine = FundamentalEngine(verbose=True)
    engine.run_weekly_scan(symbols=symbols)
