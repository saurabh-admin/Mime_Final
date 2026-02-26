"""
╔══════════════════════════════════════════════════════════════════════╗
║  AETHERTRADER v3.0 — Naked Options Trading Model (Indian Markets)  ║
║  Built for NIFTY 50 & BANK NIFTY on NSE                           ║
║  100% separate from NEXUS core                                     ║
╚══════════════════════════════════════════════════════════════════════╝

Requirements:
    pip install requests pandas numpy yfinance

Data Sources:
    - NSE India API (option chain, PCR, max pain)
    - yfinance (spot price fallback, India VIX)

Usage:
    trader = AetherOptionsTrader(account_size=200000)
    signal = trader.generate_signal("NIFTY")
    print(signal)
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ═══════════════════════════════════════════════════════════════
#  NSE DATA FETCHER — Live Option Chain, PCR, Max Pain
# ═══════════════════════════════════════════════════════════════

class NSEDataFetcher:
    """Direct NSE India API access for live options data."""

    BASE_URL = "https://www.nseindia.com"
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Referer": "https://www.nseindia.com/option-chain",
    }

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)
        self.cookies_set = False

    def _set_cookies(self):
        """Hit NSE homepage first to get session cookies (required)."""
        try:
            r = self.session.get(self.BASE_URL, timeout=10)
            r.raise_for_status()
            self.cookies_set = True
            time.sleep(0.5)  # Rate limit respect
        except Exception as e:
            print(f"[NSE] Cookie setup failed: {e}")
            self.cookies_set = False

    def _get(self, endpoint: str) -> dict:
        """GET request with automatic cookie refresh."""
        if not self.cookies_set:
            self._set_cookies()

        url = f"{self.BASE_URL}{endpoint}"
        try:
            r = self.session.get(url, timeout=15)
            if r.status_code == 401:
                # Cookies expired — refresh and retry
                self._set_cookies()
                r = self.session.get(url, timeout=15)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print(f"[NSE] Request failed for {endpoint}: {e}")
            return {}

    def get_option_chain(self, symbol: str = "NIFTY") -> dict:
        """Fetch full option chain from NSE."""
        endpoint = f"/api/option-chain-indices?symbol={symbol}"
        return self._get(endpoint)

    def get_india_vix(self) -> float:
        """Fetch live India VIX."""
        try:
            import yfinance as yf
            data = yf.download("^INDIAVIX", period="5d", progress=False)
            if len(data) > 0:
                return round(float(data["Close"].iloc[-1]), 2)
        except Exception:
            pass
        # Fallback: try NSE API
        try:
            data = self._get("/api/allIndices")
            for idx in data.get("data", []):
                if "VIX" in idx.get("index", "").upper():
                    return round(float(idx["last"]), 2)
        except Exception:
            pass
        return 13.0  # Safe fallback

    def get_spot_price(self, symbol: str = "NIFTY") -> float:
        """Fetch live spot price from NSE."""
        try:
            data = self._get("/api/allIndices")
            target = "NIFTY 50" if symbol == "NIFTY" else "NIFTY BANK"
            for idx in data.get("data", []):
                if idx.get("index") == target:
                    return round(float(idx["last"]), 2)
        except Exception:
            pass
        # Fallback to yfinance
        try:
            import yfinance as yf
            yf_sym = "^NSEI" if symbol == "NIFTY" else "^NSEBANK"
            data = yf.download(yf_sym, period="1d", progress=False)
            if len(data) > 0:
                return round(float(data["Close"].iloc[-1]), 2)
        except Exception:
            pass
        return 0.0


# ═══════════════════════════════════════════════════════════════
#  OPTION CHAIN ANALYTICS — PCR, Max Pain, IV, Greeks
# ═══════════════════════════════════════════════════════════════

class OptionChainAnalytics:
    """Compute PCR, max pain, IV skew from live NSE option chain."""

    @staticmethod
    def parse_chain(raw_data: dict) -> pd.DataFrame:
        """Parse NSE option chain JSON into a clean DataFrame."""
        records = raw_data.get("records", {})
        chain_data = records.get("data", [])
        if not chain_data:
            return pd.DataFrame()

        rows = []
        for entry in chain_data:
            strike = entry.get("strikePrice", 0)
            ce = entry.get("CE", {})
            pe = entry.get("PE", {})
            rows.append({
                "strike": strike,
                "ce_oi": ce.get("openInterest", 0),
                "ce_chg_oi": ce.get("changeinOpenInterest", 0),
                "ce_volume": ce.get("totalTradedVolume", 0),
                "ce_iv": ce.get("impliedVolatility", 0),
                "ce_ltp": ce.get("lastPrice", 0),
                "ce_bid": ce.get("bidprice", 0),
                "ce_ask": ce.get("askPrice", 0),
                "pe_oi": pe.get("openInterest", 0),
                "pe_chg_oi": pe.get("changeinOpenInterest", 0),
                "pe_volume": pe.get("totalTradedVolume", 0),
                "pe_iv": pe.get("impliedVolatility", 0),
                "pe_ltp": pe.get("lastPrice", 0),
                "pe_bid": pe.get("bidprice", 0),
                "pe_ask": pe.get("askPrice", 0),
            })

        df = pd.DataFrame(rows)
        df = df[(df["ce_oi"] > 0) | (df["pe_oi"] > 0)]  # Remove empty strikes
        return df

    @staticmethod
    def compute_pcr(df: pd.DataFrame) -> dict:
        """Compute Put-Call Ratio (OI-based and volume-based)."""
        if df.empty:
            return {"pcr_oi": 0.95, "pcr_volume": 0.95}

        total_ce_oi = df["ce_oi"].sum()
        total_pe_oi = df["pe_oi"].sum()
        total_ce_vol = df["ce_volume"].sum()
        total_pe_vol = df["pe_volume"].sum()

        pcr_oi = round(total_pe_oi / max(total_ce_oi, 1), 3)
        pcr_vol = round(total_pe_vol / max(total_ce_vol, 1), 3)

        return {"pcr_oi": pcr_oi, "pcr_volume": pcr_vol}

    @staticmethod
    def compute_max_pain(df: pd.DataFrame) -> int:
        """
        Max Pain = strike where total option buyers' losses are maximized.
        For each candidate strike, sum the intrinsic pain on all CE and PE writers.
        """
        if df.empty:
            return 0

        strikes = df["strike"].values
        min_pain = float("inf")
        max_pain_strike = 0

        for candidate in strikes:
            ce_pain = np.sum(df["ce_oi"].values * np.maximum(candidate - strikes, 0))
            pe_pain = np.sum(df["pe_oi"].values * np.maximum(strikes - candidate, 0))
            total_pain = ce_pain + pe_pain

            if total_pain < min_pain:
                min_pain = total_pain
                max_pain_strike = int(candidate)

        return max_pain_strike

    @staticmethod
    def get_atm_iv(df: pd.DataFrame, spot: float) -> dict:
        """Get ATM implied volatility for calls and puts."""
        if df.empty:
            return {"ce_iv": 15.0, "pe_iv": 15.0, "iv_skew": 0.0}

        # Find nearest ATM strike
        df_copy = df.copy()
        df_copy["dist"] = abs(df_copy["strike"] - spot)
        atm = df_copy.loc[df_copy["dist"].idxmin()]

        ce_iv = atm["ce_iv"] if atm["ce_iv"] > 0 else 15.0
        pe_iv = atm["pe_iv"] if atm["pe_iv"] > 0 else 15.0

        return {
            "ce_iv": round(ce_iv, 2),
            "pe_iv": round(pe_iv, 2),
            "iv_skew": round(pe_iv - ce_iv, 2),
        }

    @staticmethod
    def get_oi_concentration(df: pd.DataFrame, spot: float, n_strikes: int = 5) -> dict:
        """Find highest OI concentration zones (support/resistance)."""
        if df.empty:
            return {"resistance": 0, "support": 0}

        # Highest CE OI = resistance (call writers defend here)
        ce_sorted = df.nlargest(n_strikes, "ce_oi")
        resistance = int(ce_sorted.iloc[0]["strike"])

        # Highest PE OI = support (put writers defend here)
        pe_sorted = df.nlargest(n_strikes, "pe_oi")
        support = int(pe_sorted.iloc[0]["strike"])

        return {
            "resistance": resistance,
            "support": support,
            "ce_top_oi_strikes": ce_sorted["strike"].astype(int).tolist(),
            "pe_top_oi_strikes": pe_sorted["strike"].astype(int).tolist(),
        }

    @staticmethod
    def get_expiry_list(raw_data: dict) -> list:
        """Extract available expiry dates."""
        records = raw_data.get("records", {})
        return records.get("expiryDates", [])

    @staticmethod
    def get_current_expiry(raw_data: dict) -> str:
        """Get nearest expiry date."""
        expiries = OptionChainAnalytics.get_expiry_list(raw_data)
        return expiries[0] if expiries else ""


# ═══════════════════════════════════════════════════════════════
#  SITUATIONAL AWARENESS — Macro Score Engine
# ═══════════════════════════════════════════════════════════════

class SituationalAwareness:
    """
    Multi-factor macro scoring engine.
    Inputs: VIX, FII/DII flow, PCR, Max Pain, IV skew, OI concentration.
    Output: Directional bias score (0-100).
    """

    def __init__(self):
        self.vix = 13.0
        self.fii_flow = 0.0   # Crores — update manually or from API
        self.dii_flow = 0.0   # Crores

    def set_flows(self, fii: float, dii: float):
        """Manually set FII/DII flows (in crores)."""
        self.fii_flow = fii
        self.dii_flow = dii

    def compute_score(
        self,
        spot: float,
        vix: float,
        pcr_oi: float,
        max_pain: int,
        iv_skew: float = 0.0,
        resistance: int = 0,
        support: int = 0,
    ) -> dict:
        """
        Compute macro score from multiple factors.

        Score > 65  → Bullish (favor selling puts / buying calls)
        Score 45-65 → Neutral (no naked trades)
        Score < 45  → Bearish (favor selling calls / buying puts)

        Each factor contributes to a normalized 0-100 scale.
        """
        components = {}

        # ── Factor 1: VIX (weight 20%) ──
        # Low VIX = bullish (premium selling friendly)
        # VIX 10-14 = bullish, 14-18 = neutral, 18+ = bearish
        if vix <= 12:
            vix_score = 80
        elif vix <= 15:
            vix_score = 65
        elif vix <= 18:
            vix_score = 50
        elif vix <= 22:
            vix_score = 35
        else:
            vix_score = 20
        components["vix"] = {"score": vix_score, "weight": 0.20, "value": vix}

        # ── Factor 2: PCR OI (weight 20%) ──
        # PCR > 1.2 = bullish (more put writing = support)
        # PCR 0.8-1.2 = neutral
        # PCR < 0.8 = bearish (more call writing = resistance)
        if pcr_oi > 1.3:
            pcr_score = 85
        elif pcr_oi > 1.1:
            pcr_score = 70
        elif pcr_oi > 0.9:
            pcr_score = 50
        elif pcr_oi > 0.7:
            pcr_score = 35
        else:
            pcr_score = 20
        components["pcr"] = {"score": pcr_score, "weight": 0.20, "value": pcr_oi}

        # ── Factor 3: Spot vs Max Pain (weight 20%) ──
        # Spot above max pain = bullish momentum
        # Spot near max pain = neutral (magnetic pull)
        # Spot below max pain = bearish
        if max_pain > 0:
            mp_diff_pct = ((spot - max_pain) / max_pain) * 100
            if mp_diff_pct > 1.0:
                mp_score = 75
            elif mp_diff_pct > 0.2:
                mp_score = 60
            elif mp_diff_pct > -0.2:
                mp_score = 50
            elif mp_diff_pct > -1.0:
                mp_score = 40
            else:
                mp_score = 25
        else:
            mp_score = 50
            mp_diff_pct = 0
        components["max_pain"] = {"score": mp_score, "weight": 0.20, "value": max_pain}

        # ── Factor 4: IV Skew (weight 15%) ──
        # Positive skew (PE IV > CE IV) = fear = contrarian bullish
        # Negative skew = complacency = contrarian bearish
        if iv_skew > 3:
            skew_score = 70  # Fear → contrarian bullish
        elif iv_skew > 0:
            skew_score = 55
        elif iv_skew > -3:
            skew_score = 45
        else:
            skew_score = 30  # Complacency
        components["iv_skew"] = {"score": skew_score, "weight": 0.15, "value": iv_skew}

        # ── Factor 5: FII/DII Net Flow (weight 15%) ──
        # Normalized: net flow / 2000 (typical daily range)
        net_flow = self.fii_flow + self.dii_flow
        flow_normalized = np.clip(net_flow / 2000, -1, 1)
        flow_score = 50 + flow_normalized * 30
        components["fii_dii"] = {
            "score": round(flow_score, 1),
            "weight": 0.15,
            "value": {"fii": self.fii_flow, "dii": self.dii_flow, "net": net_flow},
        }

        # ── Factor 6: OI Concentration (weight 10%) ──
        # Spot closer to support = bullish cushion
        # Spot closer to resistance = bearish cap
        if resistance > 0 and support > 0 and resistance != support:
            range_total = resistance - support
            spot_position = (spot - support) / range_total  # 0 = at support, 1 = at resistance
            oi_score = 70 - spot_position * 40  # Near support = higher score
        else:
            oi_score = 50
            spot_position = 0.5
        components["oi_range"] = {
            "score": round(oi_score, 1),
            "weight": 0.10,
            "value": {"support": support, "resistance": resistance},
        }

        # ── Weighted Final Score ──
        total_score = sum(
            comp["score"] * comp["weight"] for comp in components.values()
        )
        total_score = round(np.clip(total_score, 0, 100), 1)

        # ── Determine Bias ──
        if total_score >= 65:
            bias = "BULLISH"
        elif total_score <= 45:
            bias = "BEARISH"
        else:
            bias = "NEUTRAL"

        return {
            "score": total_score,
            "bias": bias,
            "components": components,
        }


# ═══════════════════════════════════════════════════════════════
#  RISK MANAGEMENT — Position Sizing, Stop Loss, Filters
# ═══════════════════════════════════════════════════════════════

class RiskManager:
    """Risk guardrails for naked option selling."""

    def __init__(self, account_size: float, max_risk_pct: float = 2.0):
        self.account_size = account_size
        self.max_risk_pct = max_risk_pct  # Max % of account at risk per trade
        self.max_risk_amount = account_size * (max_risk_pct / 100)

    def compute_lot_size(self, index: str) -> int:
        """NSE lot sizes (as of 2024-25)."""
        lots = {"NIFTY": 25, "BANKNIFTY": 15, "FINNIFTY": 25}
        return lots.get(index, 25)

    def compute_quantity(self, premium: float, index: str) -> dict:
        """
        Position sizing based on max risk.
        For naked options, risk = premium received × lot_size × num_lots.
        We cap risk at max_risk_pct of account.
        """
        lot_size = self.compute_lot_size(index)
        if premium <= 0:
            return {"lots": 0, "qty": 0, "margin_est": 0, "risk": 0}

        risk_per_lot = premium * lot_size * 2  # 2x premium as rough stop
        max_lots = max(1, int(self.max_risk_amount / risk_per_lot))

        # Margin estimate (rough: ~1 lakh per NIFTY lot, ~1.2L per BANKNIFTY)
        margin_per_lot = 100000 if index == "NIFTY" else 120000
        affordable_lots = max(1, int(self.account_size * 0.5 / margin_per_lot))

        final_lots = min(max_lots, affordable_lots)

        return {
            "lots": final_lots,
            "qty": final_lots * lot_size,
            "lot_size": lot_size,
            "margin_est": final_lots * margin_per_lot,
            "risk_per_lot": round(risk_per_lot, 2),
            "max_risk": round(self.max_risk_amount, 2),
        }

    def compute_stop_loss(self, premium: float, multiplier: float = 2.0) -> dict:
        """
        Stop loss for naked option selling.
        Standard: exit if premium doubles (2x entry).
        """
        sl_premium = round(premium * multiplier, 2)
        return {
            "entry_premium": premium,
            "sl_premium": sl_premium,
            "sl_multiplier": multiplier,
            "rule": f"Exit if premium reaches ₹{sl_premium} ({multiplier}x entry)",
        }

    @staticmethod
    def expiry_filter(expiry_date_str: str, min_dte: int = 2, max_dte: int = 15) -> dict:
        """
        Filter: avoid trades too close to expiry (gamma risk)
        or too far out (theta decay too slow).
        """
        try:
            # NSE format: "27-Feb-2025" or similar
            for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%B-%Y"):
                try:
                    exp_date = datetime.strptime(expiry_date_str, fmt)
                    break
                except ValueError:
                    continue
            else:
                return {"pass": False, "dte": -1, "reason": "Cannot parse expiry date"}

            dte = (exp_date - datetime.now()).days

            if dte < min_dte:
                return {"pass": False, "dte": dte, "reason": f"Too close to expiry ({dte} DTE < {min_dte})"}
            elif dte > max_dte:
                return {"pass": False, "dte": dte, "reason": f"Too far from expiry ({dte} DTE > {max_dte})"}
            else:
                return {"pass": True, "dte": dte, "reason": f"DTE {dte} within range [{min_dte}-{max_dte}]"}
        except Exception as e:
            return {"pass": False, "dte": -1, "reason": f"Date error: {e}"}

    @staticmethod
    def vix_filter(vix: float, max_vix: float = 22.0) -> dict:
        """Block naked selling when VIX is too high (premium looks attractive but risk is extreme)."""
        if vix > max_vix:
            return {"pass": False, "reason": f"VIX {vix} > {max_vix} — too volatile for naked selling"}
        return {"pass": True, "reason": f"VIX {vix} within safe range"}

    @staticmethod
    def premium_filter(premium: float, min_premium: float = 30.0) -> dict:
        """Don't sell options with premium too low (not worth the risk)."""
        if premium < min_premium:
            return {"pass": False, "reason": f"Premium ₹{premium} < min ₹{min_premium}"}
        return {"pass": True, "reason": f"Premium ₹{premium} acceptable"}


# ═══════════════════════════════════════════════════════════════
#  STRIKE SELECTOR — Intelligent OTM Strike Picking
# ═══════════════════════════════════════════════════════════════

class StrikeSelector:
    """Select optimal strikes for naked option selling."""

    @staticmethod
    def select_strike(
        df: pd.DataFrame,
        spot: float,
        direction: str,  # "CE" or "PE"
        max_pain: int,
        resistance: int,
        support: int,
        min_premium: float = 30.0,
    ) -> dict:
        """
        Select OTM strike for naked selling.

        CE selling: pick strike above resistance / max pain
        PE selling: pick strike below support / max pain
        """
        if df.empty:
            return {"strike": 0, "premium": 0, "reason": "No chain data"}

        if direction == "CE":
            # Sell calls ABOVE resistance
            buffer = max(resistance, max_pain)
            candidates = df[df["strike"] > buffer].copy()
            if candidates.empty:
                candidates = df[df["strike"] > spot + 100].copy()
            if candidates.empty:
                return {"strike": 0, "premium": 0, "reason": "No suitable CE strike"}

            # Pick strike with best premium/risk ratio
            candidates = candidates[candidates["ce_ltp"] >= min_premium]
            if candidates.empty:
                # Relax premium filter
                candidates = df[df["strike"] > buffer].copy()
                if candidates.empty:
                    return {"strike": 0, "premium": 0, "reason": "No CE strike with min premium"}

            # Prefer strike with high OI (more liquid) and decent premium
            candidates["score"] = (
                candidates["ce_ltp"] * 0.4
                + candidates["ce_oi"] / candidates["ce_oi"].max() * 100 * 0.4
                + (candidates["strike"] - spot) / spot * 100 * 0.2
            )
            best = candidates.loc[candidates["score"].idxmax()]

            return {
                "strike": int(best["strike"]),
                "premium": round(float(best["ce_ltp"]), 2),
                "iv": round(float(best["ce_iv"]), 2),
                "oi": int(best["ce_oi"]),
                "otm_pct": round((best["strike"] - spot) / spot * 100, 2),
                "direction": "CE",
            }

        elif direction == "PE":
            # Sell puts BELOW support
            buffer = min(support, max_pain)
            candidates = df[df["strike"] < buffer].copy()
            if candidates.empty:
                candidates = df[df["strike"] < spot - 100].copy()
            if candidates.empty:
                return {"strike": 0, "premium": 0, "reason": "No suitable PE strike"}

            candidates = candidates[candidates["pe_ltp"] >= min_premium]
            if candidates.empty:
                candidates = df[df["strike"] < buffer].copy()
                if candidates.empty:
                    return {"strike": 0, "premium": 0, "reason": "No PE strike with min premium"}

            candidates["score"] = (
                candidates["pe_ltp"] * 0.4
                + candidates["pe_oi"] / candidates["pe_oi"].max() * 100 * 0.4
                + (spot - candidates["strike"]) / spot * 100 * 0.2
            )
            best = candidates.loc[candidates["score"].idxmax()]

            return {
                "strike": int(best["strike"]),
                "premium": round(float(best["pe_ltp"]), 2),
                "iv": round(float(best["pe_iv"]), 2),
                "oi": int(best["pe_oi"]),
                "otm_pct": round((spot - best["strike"]) / spot * 100, 2),
                "direction": "PE",
            }

        return {"strike": 0, "premium": 0, "reason": "Invalid direction"}


# ═══════════════════════════════════════════════════════════════
#  AETHER OPTIONS TRADER — Main Signal Engine
# ═══════════════════════════════════════════════════════════════

class AetherOptionsTrader:
    """
    Complete naked options trading signal generator for Indian markets.

    Flow:
    1. Fetch live option chain from NSE
    2. Compute PCR, max pain, IV skew, OI zones
    3. Run macro scoring engine
    4. Apply risk filters (VIX, DTE, premium)
    5. Select optimal strike
    6. Size position and set stop loss
    7. Return actionable signal
    """

    def __init__(self, account_size: float = 200000, max_risk_pct: float = 2.0):
        self.nse = NSEDataFetcher()
        self.analytics = OptionChainAnalytics()
        self.awareness = SituationalAwareness()
        self.risk = RiskManager(account_size, max_risk_pct)
        self.strike_selector = StrikeSelector()

    def set_flows(self, fii: float, dii: float):
        """Update FII/DII data (manual input — no free API for this)."""
        self.awareness.set_flows(fii, dii)

    def generate_signal(self, index: str = "NIFTY") -> dict:
        """
        Generate complete trading signal with all data computed live.

        Returns dict with:
          - signal: SELL_CE / SELL_PE / HOLD
          - strike, premium, qty, lots
          - macro_score, bias, all components
          - risk: stop loss, filters
          - chain_snapshot: PCR, max pain, IV, OI zones
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        result = {
            "timestamp": timestamp,
            "index": index,
            "signal": "HOLD",
            "reason": "",
        }

        # ── Step 1: Fetch spot price ──
        spot = self.nse.get_spot_price(index)
        if spot == 0:
            result["reason"] = "Cannot fetch spot price — market may be closed"
            return result
        result["spot"] = spot

        # ── Step 2: Fetch India VIX ──
        vix = self.nse.get_india_vix()
        result["vix"] = vix

        # ── Step 3: VIX filter ──
        vix_check = self.risk.vix_filter(vix)
        if not vix_check["pass"]:
            result["reason"] = vix_check["reason"]
            result["signal"] = "HOLD"
            return result

        # ── Step 4: Fetch option chain ──
        raw_chain = self.nse.get_option_chain(index)
        if not raw_chain:
            result["reason"] = "Cannot fetch option chain — pre-market or NSE down"
            return result

        # ── Step 5: Parse chain and compute analytics ──
        df = self.analytics.parse_chain(raw_chain)
        if df.empty:
            result["reason"] = "Empty option chain data"
            return result

        pcr = self.analytics.compute_pcr(df)
        max_pain = self.analytics.compute_max_pain(df)
        iv_data = self.analytics.get_atm_iv(df, spot)
        oi_zones = self.analytics.get_oi_concentration(df, spot)
        expiry = self.analytics.get_current_expiry(raw_chain)

        result["chain_snapshot"] = {
            "pcr_oi": pcr["pcr_oi"],
            "pcr_volume": pcr["pcr_volume"],
            "max_pain": max_pain,
            "atm_ce_iv": iv_data["ce_iv"],
            "atm_pe_iv": iv_data["pe_iv"],
            "iv_skew": iv_data["iv_skew"],
            "oi_resistance": oi_zones["resistance"],
            "oi_support": oi_zones["support"],
            "expiry": expiry,
        }

        # ── Step 6: Expiry filter ──
        if expiry:
            dte_check = self.risk.expiry_filter(expiry)
            result["dte"] = dte_check["dte"]
            if not dte_check["pass"]:
                result["reason"] = dte_check["reason"]
                result["signal"] = "HOLD"
                return result

        # ── Step 7: Macro score ──
        macro = self.awareness.compute_score(
            spot=spot,
            vix=vix,
            pcr_oi=pcr["pcr_oi"],
            max_pain=max_pain,
            iv_skew=iv_data["iv_skew"],
            resistance=oi_zones["resistance"],
            support=oi_zones["support"],
        )
        result["macro_score"] = macro["score"]
        result["bias"] = macro["bias"]
        result["macro_components"] = macro["components"]

        # ── Step 8: Determine direction ──
        if macro["bias"] == "BULLISH":
            # Bullish → sell puts (collect premium, market goes up)
            direction = "PE"
            signal_type = "SELL_PE"
        elif macro["bias"] == "BEARISH":
            # Bearish → sell calls (collect premium, market goes down)
            direction = "CE"
            signal_type = "SELL_CE"
        else:
            result["signal"] = "HOLD"
            result["reason"] = f"Neutral bias (score: {macro['score']}) — no edge"
            return result

        # ── Step 9: Select strike ──
        strike_info = self.strike_selector.select_strike(
            df=df,
            spot=spot,
            direction=direction,
            max_pain=max_pain,
            resistance=oi_zones["resistance"],
            support=oi_zones["support"],
        )

        if strike_info["strike"] == 0:
            result["signal"] = "HOLD"
            result["reason"] = f"No suitable {direction} strike: {strike_info.get('reason', '')}"
            return result

        # ── Step 10: Premium filter ──
        prem_check = self.risk.premium_filter(strike_info["premium"])
        if not prem_check["pass"]:
            result["signal"] = "HOLD"
            result["reason"] = prem_check["reason"]
            return result

        # ── Step 11: Position sizing ──
        sizing = self.risk.compute_quantity(strike_info["premium"], index)

        # ── Step 12: Stop loss ──
        sl = self.risk.compute_stop_loss(strike_info["premium"])

        # ── Final Signal ──
        result["signal"] = signal_type
        result["trade"] = {
            "strike": strike_info["strike"],
            "option_type": direction,
            "premium": strike_info["premium"],
            "iv": strike_info["iv"],
            "oi": strike_info["oi"],
            "otm_pct": strike_info["otm_pct"],
            "expiry": expiry,
        }
        result["position"] = sizing
        result["stop_loss"] = sl
        result["reason"] = (
            f"{signal_type} @ {strike_info['strike']}{direction} "
            f"| Premium ₹{strike_info['premium']} "
            f"| Score {macro['score']} ({macro['bias']})"
        )

        return result

    def print_signal(self, signal: dict):
        """Pretty-print the signal for terminal use."""
        print("\n" + "=" * 70)
        print(f"  AETHERTRADER v3.0 — {signal.get('index', 'NIFTY')} Signal")
        print(f"  {signal.get('timestamp', '')}")
        print("=" * 70)

        print(f"\n  📊 SPOT:  ₹{signal.get('spot', 'N/A')}")
        print(f"  📈 VIX:   {signal.get('vix', 'N/A')}")

        snap = signal.get("chain_snapshot", {})
        if snap:
            print(f"\n  ── Chain Snapshot ──")
            print(f"  PCR (OI):     {snap.get('pcr_oi', '-')}")
            print(f"  PCR (Vol):    {snap.get('pcr_volume', '-')}")
            print(f"  Max Pain:     ₹{snap.get('max_pain', '-')}")
            print(f"  ATM CE IV:    {snap.get('atm_ce_iv', '-')}%")
            print(f"  ATM PE IV:    {snap.get('atm_pe_iv', '-')}%")
            print(f"  IV Skew:      {snap.get('iv_skew', '-')}")
            print(f"  OI Resist:    ₹{snap.get('oi_resistance', '-')}")
            print(f"  OI Support:   ₹{snap.get('oi_support', '-')}")
            print(f"  Expiry:       {snap.get('expiry', '-')}")

        print(f"\n  ── Macro Score ──")
        print(f"  Score:  {signal.get('macro_score', '-')} / 100")
        print(f"  Bias:   {signal.get('bias', '-')}")

        if signal.get("macro_components"):
            for name, comp in signal["macro_components"].items():
                print(f"    {name:12s}  →  {comp['score']:5.1f}  (wt: {comp['weight']})")

        sig = signal.get("signal", "HOLD")
        print(f"\n  ══ SIGNAL: {sig} ══")

        if sig != "HOLD":
            trade = signal.get("trade", {})
            pos = signal.get("position", {})
            sl = signal.get("stop_loss", {})
            print(f"\n  ── Trade Details ──")
            print(f"  Strike:    {trade.get('strike', '-')} {trade.get('option_type', '-')}")
            print(f"  Premium:   ₹{trade.get('premium', '-')}")
            print(f"  IV:        {trade.get('iv', '-')}%")
            print(f"  OTM:       {trade.get('otm_pct', '-')}%")
            print(f"  Expiry:    {trade.get('expiry', '-')}")
            print(f"\n  ── Position Size ──")
            print(f"  Lots:      {pos.get('lots', '-')} × {pos.get('lot_size', '-')}")
            print(f"  Qty:       {pos.get('qty', '-')}")
            print(f"  Margin:    ~₹{pos.get('margin_est', '-'):,}")
            print(f"  Max Risk:  ₹{pos.get('max_risk', '-'):,}")
            print(f"\n  ── Stop Loss ──")
            print(f"  {sl.get('rule', '-')}")
        else:
            print(f"  Reason: {signal.get('reason', 'No signal')}")

        print("\n" + "=" * 70)


# ═══════════════════════════════════════════════════════════════
#  MAIN — Run Signals
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n🚀 Initializing AetherTrader v3.0 for Indian Markets...\n")

    # Initialize with your account size
    trader = AetherOptionsTrader(account_size=200000, max_risk_pct=2.0)

    # Set FII/DII flows manually (update daily from moneycontrol/trendlyne)
    trader.set_flows(fii=-972, dii=1667)

    # Generate signals
    for index in ["NIFTY", "BANKNIFTY"]:
        print(f"\n⏳ Fetching live data for {index}...")
        signal = trader.generate_signal(index)
        trader.print_signal(signal)

    print("\n✅ Done. Trade safe!\n")
