"""
╔══════════════════════════════════════════════════════════════════════╗
║  EventCalendar v1.0 — Dividend & Macro Event Intelligence          ║
║                                                                     ║
║  Two engines:                                                       ║
║  1. DividendAnalyzer — growth/deceleration, payout health, ex-date ║
║  2. EventCalendar — earnings, RBI MPC, budget, expiry proximity    ║
║                                                                     ║
║  Why it matters for options:                                        ║
║    • Ex-dividend: stock drops by div → CE loses, PE gains           ║
║      BSM must adjust: S_adj = S - PV(dividend)                     ║
║    • Earnings: IV inflates 2-3 weeks before, crushes 1 day after   ║
║      → sell premium INTO earnings if IV rank > 70                  ║
║      → don't sell premium THROUGH earnings (gap risk)              ║
║    • RBI MPC: NIFTY/BANKNIFTY IV spikes 3-5 days before           ║
║      → affects all index option strategies                         ║
║    • Dividend deceleration: fundamental deterioration signal        ║
║      → reduces conviction on bullish directional trades             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import numpy as np
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import json, os

# ═══════════════════════════════════════════════════════════════
#  DIVIDEND ANALYZER
# ═══════════════════════════════════════════════════════════════

@dataclass
class DividendProfile:
    symbol: str
    current_yield: float = 0.0        # trailing 12m yield %
    payout_ratio: float = 0.0         # dividends / earnings
    div_growth_1y: float = 0.0        # YoY growth %
    div_growth_3y_cagr: float = 0.0   # 3-year CAGR %
    div_growth_5y_cagr: float = 0.0   # 5-year CAGR %
    consecutive_increases: int = 0     # streak of annual increases
    ex_date: Optional[date] = None    # next/last ex-dividend date
    days_to_ex: Optional[int] = None  # trading days to ex-date
    annual_dividend: float = 0.0      # Rs per share
    deceleration_flag: bool = False   # True if growth slowing
    health_score: float = 50.0        # 0-100 dividend health
    bsm_adjustment: float = 0.0      # PV(div) to subtract from spot


class DividendAnalyzer:
    """
    Tracks dividend growth, deceleration, and ex-date impact on options.
    
    Deceleration detection:
    - If 1Y growth < 3Y CAGR < 5Y CAGR → decelerating (bad)
    - If payout ratio > 80% → unsustainable  
    - If consecutive increases broken → red flag
    
    Options impact:
    - Ex-date within 30 days → adjust BSM spot price
    - Deceleration → reduce score on bullish strategies
    """

    @staticmethod
    def analyze(symbol: str, dividends, info: dict = None,
                risk_free_rate: float = 0.07) -> DividendProfile:
        """
        Analyze dividend history from yfinance.
        
        Args:
            symbol: stock ticker
            dividends: pd.Series from yf.Ticker.dividends
            info: dict from yf.Ticker.info
        """
        profile = DividendProfile(symbol=symbol)

        if dividends is None or len(dividends) == 0:
            profile.health_score = 50  # No dividend = neutral, not bad
            return profile

        # Current yield and payout from info
        if info:
            # yfinance dividendYield is already in percentage form (0.39 = 0.39%)
            profile.current_yield = round((info.get('dividendYield', 0) or 0), 2)
            profile.payout_ratio = round((info.get('payoutRatio', 0) or 0) * 100, 1)

        # Annual dividends (calendar year)
        try:
            annual = dividends.resample('YE').sum()
            annual = annual[annual > 0]  # drop zero years
        except Exception:
            return profile

        if len(annual) == 0:
            return profile

        profile.annual_dividend = float(annual.iloc[-1])
        vals = annual.values

        # Growth rates
        if len(vals) >= 2 and vals[-2] > 0:
            profile.div_growth_1y = (vals[-1] - vals[-2]) / vals[-2] * 100

        if len(vals) >= 4 and vals[-4] > 0:
            profile.div_growth_3y_cagr = ((vals[-1] / vals[-4]) ** (1/3) - 1) * 100

        if len(vals) >= 6 and vals[-6] > 0:
            profile.div_growth_5y_cagr = ((vals[-1] / vals[-6]) ** (1/5) - 1) * 100

        # Consecutive increases
        streak = 0
        for i in range(len(vals)-1, 0, -1):
            if vals[i] >= vals[i-1]:
                streak += 1
            else:
                break
        profile.consecutive_increases = streak

        # Deceleration detection
        # Pattern: recent growth slowing relative to long-term trend
        if profile.div_growth_5y_cagr > 3:  # only meaningful if there's a growth trend
            if (profile.div_growth_1y < profile.div_growth_3y_cagr < profile.div_growth_5y_cagr):
                profile.deceleration_flag = True
            elif profile.div_growth_1y < 0 and profile.div_growth_3y_cagr > 0:
                profile.deceleration_flag = True  # Cut after growth = worse
            elif profile.div_growth_1y < profile.div_growth_5y_cagr * 0.3:
                profile.deceleration_flag = True  # Growth fell to <30% of trend

        # Ex-dividend date
        if info and info.get('exDividendDate'):
            try:
                ex_ts = info['exDividendDate']
                if isinstance(ex_ts, (int, float)):
                    ex_dt = date.fromtimestamp(ex_ts)
                else:
                    ex_dt = ex_ts if isinstance(ex_ts, date) else date.today()
                profile.ex_date = ex_dt
                delta = (ex_dt - date.today()).days
                profile.days_to_ex = delta if delta > -30 else None

                # BSM adjustment: PV(dividend) if ex-date within option expiry
                if 0 < delta <= 30:
                    T_ex = delta / 365
                    profile.bsm_adjustment = profile.annual_dividend * np.exp(-risk_free_rate * T_ex)
            except Exception:
                pass

        # Health score (0-100)
        score = 50.0  # baseline
        # Growth contribution
        if profile.div_growth_1y > 15: score += 15
        elif profile.div_growth_1y > 5: score += 10
        elif profile.div_growth_1y > 0: score += 5
        elif profile.div_growth_1y < -10: score -= 15
        elif profile.div_growth_1y < 0: score -= 10

        # Consistency
        score += min(15, profile.consecutive_increases * 3)

        # Payout sustainability
        if 20 < profile.payout_ratio < 60: score += 10  # healthy range
        elif profile.payout_ratio > 90: score -= 15       # unsustainable
        elif profile.payout_ratio > 75: score -= 5

        # Deceleration penalty
        if profile.deceleration_flag: score -= 15

        # Yield bonus (if > 2% trailing)
        if profile.current_yield > 4: score += 10
        elif profile.current_yield > 2: score += 5

        profile.health_score = round(np.clip(score, 0, 100), 1)

        return profile


# ═══════════════════════════════════════════════════════════════
#  EVENT CALENDAR
# ═══════════════════════════════════════════════════════════════

@dataclass
class EventInfo:
    event_type: str       # 'earnings', 'ex_dividend', 'rbi_mpc', 'budget', 'expiry'
    date: date
    symbol: str = ''      # '' for macro events
    days_away: int = 0
    impact: str = 'LOW'   # LOW, MEDIUM, HIGH, CRITICAL
    iv_effect: str = ''   # 'IV_INFLATE', 'IV_CRUSH', 'IV_SPIKE'
    action: str = ''      # trading recommendation


class EventCalendar:
    """
    Tracks market-moving events and their impact on options pricing.
    
    Event types:
    1. Earnings — per-stock, from yfinance calendar
    2. Ex-dividend — per-stock, from yfinance info
    3. RBI MPC — macro, hardcoded (updated annually)
    4. Union Budget — macro, Feb 1 each year
    5. Monthly/Weekly expiry — derivatives calendar
    
    IV impact rules:
    - Earnings: IV inflates 15-20 days before, crushes day after
    - RBI MPC: NIFTY IV spikes 3-5 days before, normalizes after
    - Ex-dividend: minimal IV impact, but spot adjustment needed
    - Budget: major IV event, similar to earnings for NIFTY
    """

    # RBI MPC dates — FY 2025-26 and FY 2026-27
    RBI_MPC_DATES = [
        # FY 2025-26
        '2025-04-09', '2025-06-06', '2025-08-06',
        '2025-10-08', '2025-12-05', '2026-02-06',
        # FY 2026-27
        '2026-04-08', '2026-06-05', '2026-08-07',
        '2026-10-08', '2026-12-05', '2027-02-05',
    ]

    # Union Budget — typically Feb 1 each year
    BUDGET_DATES = ['2025-02-01', '2026-02-01', '2027-02-01']

    # NSE monthly expiry — last Thursday of each month
    # Weekly NIFTY/BANKNIFTY — every Thursday

    def __init__(self):
        self._stock_events: Dict[str, List[EventInfo]] = {}
        self._macro_events: List[EventInfo] = []
        self._build_macro_calendar()

    def _build_macro_calendar(self):
        """Pre-load known macro events."""
        today = date.today()

        for d in self.RBI_MPC_DATES:
            dt = datetime.strptime(d, '%Y-%m-%d').date()
            days = (dt - today).days
            if -7 <= days <= 60:  # recent or upcoming
                impact = 'HIGH' if -1 <= days <= 1 else ('MEDIUM' if days <= 5 else 'LOW')
                self._macro_events.append(EventInfo(
                    event_type='rbi_mpc', date=dt, days_away=days,
                    impact=impact,
                    iv_effect='IV_SPIKE' if 0 < days <= 5 else ('IV_CRUSH' if days <= 0 else ''),
                    action=self._rbi_action(days),
                ))

        for d in self.BUDGET_DATES:
            dt = datetime.strptime(d, '%Y-%m-%d').date()
            days = (dt - today).days
            if -7 <= days <= 60:
                self._macro_events.append(EventInfo(
                    event_type='budget', date=dt, days_away=days,
                    impact='CRITICAL' if abs(days) <= 1 else 'HIGH',
                    iv_effect='IV_SPIKE' if 0 < days <= 7 else 'IV_CRUSH',
                    action='Avoid naked selling' if 0 < days <= 3 else '',
                ))

    def _rbi_action(self, days_away: int) -> str:
        if days_away < 0:
            return 'Post-RBI: IV normalized, spreads OK'
        elif days_away <= 1:
            return 'RBI DAY: No new positions, gamma risk extreme'
        elif days_away <= 3:
            return 'Pre-RBI: Avoid NIFTY/BN naked sells, buy straddles if IV cheap'
        elif days_away <= 7:
            return 'RBI week: IV inflating, sell premium if IV rank > 70'
        return ''

    def load_stock_events(self, symbol: str, ticker_obj) -> List[EventInfo]:
        """
        Load earnings + ex-dividend events from yfinance Ticker.
        
        Args:
            symbol: e.g. 'RELIANCE'
            ticker_obj: yf.Ticker instance
        """
        events = []
        today = date.today()

        try:
            cal = ticker_obj.calendar
            if isinstance(cal, dict):
                # Earnings dates
                earn_dates = cal.get('Earnings Date', [])
                if not isinstance(earn_dates, list):
                    earn_dates = [earn_dates]
                for ed in earn_dates:
                    if isinstance(ed, date):
                        days = (ed - today).days
                        if -7 <= days <= 90:
                            events.append(EventInfo(
                                event_type='earnings', date=ed, symbol=symbol,
                                days_away=days,
                                impact='CRITICAL' if abs(days) <= 1 else (
                                        'HIGH' if days <= 7 else 'MEDIUM'),
                                iv_effect=self._earnings_iv_effect(days),
                                action=self._earnings_action(days),
                            ))

                # Ex-dividend
                ex_date = cal.get('Ex-Dividend Date')
                if isinstance(ex_date, date):
                    days = (ex_date - today).days
                    if -7 <= days <= 60:
                        events.append(EventInfo(
                            event_type='ex_dividend', date=ex_date, symbol=symbol,
                            days_away=days,
                            impact='MEDIUM' if 0 < days <= 3 else 'LOW',
                            iv_effect='',  # Ex-div doesn't move IV much
                            action=self._exdiv_action(days),
                        ))
        except Exception:
            pass

        # Add info-based ex-div if calendar didn't have it
        try:
            info = ticker_obj.info
            if info.get('exDividendDate') and not any(e.event_type == 'ex_dividend' for e in events):
                ex_ts = info['exDividendDate']
                if isinstance(ex_ts, (int, float)):
                    ex_dt = date.fromtimestamp(ex_ts)
                    days = (ex_dt - today).days
                    if -7 <= days <= 60:
                        events.append(EventInfo(
                            event_type='ex_dividend', date=ex_dt, symbol=symbol,
                            days_away=days,
                            impact='MEDIUM' if 0 < days <= 3 else 'LOW',
                            action=self._exdiv_action(days),
                        ))
        except Exception:
            pass

        self._stock_events[symbol] = events
        return events

    def _earnings_iv_effect(self, days: int) -> str:
        if days < 0: return 'IV_CRUSH'         # Post-earnings crush
        if days <= 1: return 'IV_CRUSH'         # About to crush
        if days <= 7: return 'IV_INFLATE'       # IV building up
        if days <= 20: return 'IV_INFLATE'      # Gradual IV build
        return ''

    def _earnings_action(self, days: int) -> str:
        if days < 0:
            return 'Post-earnings: IV crushed, buy premium cheap for next move'
        elif days <= 1:
            return 'EARNINGS DAY: Do NOT sell premium (gap risk). Close short gamma.'
        elif days <= 5:
            return 'Pre-earnings: Sell premium only via defined-risk (iron condor/butterfly)'
        elif days <= 15:
            return 'Earnings approaching: IV inflating. Sell premium if IV rank > 70'
        elif days <= 30:
            return 'Earnings in ~1mo: IV starting to build. Monitor IV rank'
        return ''

    def _exdiv_action(self, days: int) -> str:
        if days < 0:
            return 'Post ex-div: spot adjusted, options repriced'
        elif days <= 1:
            return 'EX-DIV TOMORROW: Adjust BSM spot by dividend amount'
        elif days <= 7:
            return 'Ex-div approaching: CEs will drop, PEs will gain by div amount'
        elif days <= 30:
            return 'Ex-div in option window: adjust spot for BSM pricing'
        return ''

    # ── Query Methods ──────────────────────────────────────────

    def get_upcoming(self, symbol: str = None, days_ahead: int = 30) -> List[EventInfo]:
        """Get all upcoming events for a symbol (or macro if symbol=None)."""
        events = []
        if symbol:
            events.extend([e for e in self._stock_events.get(symbol, [])
                           if 0 <= e.days_away <= days_ahead])
        events.extend([e for e in self._macro_events
                        if 0 <= e.days_away <= days_ahead])
        return sorted(events, key=lambda e: e.days_away)

    def nearest_event(self, symbol: str = None) -> Optional[EventInfo]:
        """Get the nearest upcoming event."""
        upcoming = self.get_upcoming(symbol, days_ahead=60)
        return upcoming[0] if upcoming else None

    def event_proximity_score(self, symbol: str = None) -> dict:
        """
        Compute event proximity impact on options trading.
        
        Returns:
            score: 0-100 (higher = more events, more caution needed)
            iv_bias: expected IV direction
            restrictions: list of trading restrictions
        """
        upcoming = self.get_upcoming(symbol, days_ahead=14)
        if not upcoming:
            return {'score': 0, 'iv_bias': 'NEUTRAL', 'restrictions': [],
                    'nearest_event': None, 'days_to_nearest': 999,
                    'events_in_14d': 0}

        score = 0
        restrictions = []
        iv_biases = []

        for e in upcoming:
            # Impact scoring by event type and proximity
            if e.event_type == 'earnings':
                if e.days_away <= 1:
                    score += 40
                    restrictions.append(f'NO naked selling — {e.symbol} earnings in {e.days_away}d')
                elif e.days_away <= 5:
                    score += 25
                    restrictions.append(f'Defined-risk only — {e.symbol} earnings in {e.days_away}d')
                elif e.days_away <= 14:
                    score += 10

            elif e.event_type == 'rbi_mpc':
                if e.days_away <= 1:
                    score += 35
                    restrictions.append(f'NO NIFTY/BN naked sells — RBI in {e.days_away}d')
                elif e.days_away <= 3:
                    score += 20
                    restrictions.append(f'NIFTY/BN spreads only — RBI in {e.days_away}d')
                elif e.days_away <= 7:
                    score += 10

            elif e.event_type == 'budget':
                if e.days_away <= 1:
                    score += 40
                    restrictions.append(f'FLAT all naked positions — Budget in {e.days_away}d')
                elif e.days_away <= 3:
                    score += 25

            elif e.event_type == 'ex_dividend':
                if e.days_away <= 3:
                    score += 5
                    restrictions.append(f'Adjust {e.symbol} spot for BSM by div amount')

            if e.iv_effect:
                iv_biases.append(e.iv_effect)

        # Determine net IV bias
        if 'IV_CRUSH' in iv_biases and any(e.days_away <= 1 for e in upcoming):
            iv_bias = 'IV_CRUSH'
        elif 'IV_INFLATE' in iv_biases:
            iv_bias = 'IV_INFLATE'
        elif 'IV_SPIKE' in iv_biases:
            iv_bias = 'IV_SPIKE'
        else:
            iv_bias = 'NEUTRAL'

        nearest = upcoming[0]
        return {
            'score': min(100, score),
            'iv_bias': iv_bias,
            'restrictions': restrictions,
            'nearest_event': f'{nearest.event_type}: {nearest.symbol or "MACRO"} in {nearest.days_away}d',
            'days_to_nearest': nearest.days_away,
            'events_in_14d': len(upcoming),
        }

    def adjust_strategy_score(self, strategy_score: float, strategy_type: str,
                              symbol: str, proximity: dict) -> float:
        """
        Adjust strategy score based on event proximity.
        
        Rules:
        - Naked selling near events → heavy penalty
        - Defined-risk spreads → mild penalty
        - Long premium near events → bonus (IV crush opportunity)
        - Directional near ex-div → adjust for known price impact
        """
        if proximity['score'] == 0:
            return strategy_score

        event_score = proximity['score']
        iv_bias = proximity['iv_bias']

        if strategy_type in ('neutral_sell',):
            # Naked selling near events = dangerous
            penalty = event_score * 0.6  # up to -60 points
            strategy_score -= penalty

        elif strategy_type in ('spread',):
            # Spreads: mild penalty (defined risk, but IV crush still hurts)
            penalty = event_score * 0.2  # up to -20 points
            strategy_score -= penalty

        elif strategy_type in ('vol_long',):
            # Long straddles BENEFIT from pre-event IV
            if iv_bias in ('IV_INFLATE', 'IV_SPIKE'):
                bonus = min(15, event_score * 0.15)
                strategy_score += bonus
            elif iv_bias == 'IV_CRUSH':
                penalty = event_score * 0.3
                strategy_score -= penalty

        elif strategy_type in ('directional_long',):
            # Directional near earnings = extra risky
            if proximity['days_to_nearest'] <= 3:
                penalty = event_score * 0.4
                strategy_score -= penalty

        return max(0, round(strategy_score, 1))

    # ── Display ────────────────────────────────────────────────

    def print_calendar(self, symbols: List[str] = None, days_ahead: int = 30):
        """Print upcoming events."""
        print(f"\n  📅 EVENT CALENDAR (next {days_ahead} days)")
        print(f"  {'─'*70}")

        # Macro events
        macro = [e for e in self._macro_events if 0 <= e.days_away <= days_ahead]
        if macro:
            print(f"  MACRO EVENTS:")
            for e in sorted(macro, key=lambda x: x.days_away):
                icon = '🏛️' if e.event_type == 'rbi_mpc' else '📋'
                print(f"    {icon} {e.event_type.upper():12} {e.date} "
                      f"({e.days_away}d) [{e.impact}] {e.action}")

        # Stock events
        if symbols:
            for sym in symbols:
                events = [e for e in self._stock_events.get(sym, [])
                          if 0 <= e.days_away <= days_ahead]
                if events:
                    print(f"  {sym}:")
                    for e in sorted(events, key=lambda x: x.days_away):
                        icon = '📊' if e.event_type == 'earnings' else '💰'
                        print(f"    {icon} {e.event_type:12} {e.date} "
                              f"({e.days_away}d) [{e.impact}] {e.action}")

        if not macro and not any(self._stock_events.get(s, []) for s in (symbols or [])):
            print(f"    No events in next {days_ahead} days")
        print(f"  {'─'*70}")


# ═══════════════════════════════════════════════════════════════
#  INTEGRATION HELPERS
# ═══════════════════════════════════════════════════════════════

def batch_load_events(symbols: List[str], calendar: EventCalendar) -> Dict[str, DividendProfile]:
    """
    Batch-load dividend profiles and events for F&O universe.
    
    Usage in AetherOptionsTrader:
        from event_calendar import EventCalendar, DividendAnalyzer, batch_load_events
        calendar = EventCalendar()
        div_profiles = batch_load_events(['RELIANCE', 'SBIN', ...], calendar)
    """
    import yfinance as yf
    profiles = {}

    for sym in symbols:
        yf_sym = sym if sym.endswith('.NS') else f'{sym}.NS'
        try:
            ticker = yf.Ticker(yf_sym)
            # Dividend profile
            profiles[sym] = DividendAnalyzer.analyze(
                sym, ticker.dividends, ticker.info)
            # Events
            calendar.load_stock_events(sym, ticker)
        except Exception as e:
            profiles[sym] = DividendProfile(symbol=sym)

    return profiles


# ═══════════════════════════════════════════════════════════════
#  STANDALONE TEST
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n📅 EventCalendar v1.0 — Dividend & Event Intelligence\n")

    try:
        import yfinance as yf

        # Test dividend analysis
        print("═" * 70)
        print("DIVIDEND ANALYSIS")
        print("═" * 70)

        for sym in ['RELIANCE.NS', 'SBIN.NS', 'ITC.NS', 'TCS.NS', 'INFY.NS']:
            t = yf.Ticker(sym)
            name = sym.replace('.NS', '')
            profile = DividendAnalyzer.analyze(name, t.dividends, t.info)
            decel = '⚠️ DECELERATING' if profile.deceleration_flag else '✅'
            if profile.ex_date:
                dtx = f'{profile.days_to_ex}d' if profile.days_to_ex is not None else 'past'
                exd = f'ex={profile.ex_date}({dtx})'
            else:
                exd = ''
            bsm = f'BSM adj=Rs{profile.bsm_adjustment:.1f}' if profile.bsm_adjustment > 0 else ''
            print(f"  {name:12} yield={profile.current_yield:.1f}% "
                  f"1Y={profile.div_growth_1y:+.0f}% "
                  f"3Y={profile.div_growth_3y_cagr:+.0f}% "
                  f"streak={profile.consecutive_increases} "
                  f"health={profile.health_score:.0f} {decel} "
                  f"{exd} {bsm}")

        # Test event calendar
        print(f"\n{'═'*70}")
        print("EVENT CALENDAR")
        print("═" * 70)

        cal = EventCalendar()

        # Load stock events
        test_symbols = ['RELIANCE', 'SBIN', 'TCS', 'INFY', 'ITC']
        for sym in test_symbols:
            t = yf.Ticker(f'{sym}.NS')
            cal.load_stock_events(sym, t)

        cal.print_calendar(test_symbols, days_ahead=60)

        # Test proximity scoring
        print(f"\n{'═'*70}")
        print("EVENT PROXIMITY SCORES")
        print("═" * 70)

        for sym in test_symbols:
            prox = cal.event_proximity_score(sym)
            print(f"  {sym:12} score={prox['score']:2d} iv={prox['iv_bias']:10} "
                  f"events_14d={prox['events_in_14d']} "
                  f"nearest={prox.get('nearest_event', 'none')}")
            for r in prox.get('restrictions', []):
                print(f"    ⚠️ {r}")

        # Test strategy adjustment
        print(f"\n{'═'*70}")
        print("STRATEGY SCORE ADJUSTMENT (example)")
        print("═" * 70)

        prox = cal.event_proximity_score('RELIANCE')
        for stype in ['neutral_sell', 'spread', 'vol_long', 'directional_long']:
            orig = 70.0
            adj = cal.adjust_strategy_score(orig, stype, 'RELIANCE', prox)
            delta = adj - orig
            print(f"  {stype:20} {orig:.0f} → {adj:.0f} ({delta:+.0f})")

    except ImportError:
        print("  yfinance not available — run: pip install yfinance")
    except Exception as e:
        import traceback
        print(f"  Error: {e}")
        traceback.print_exc()
