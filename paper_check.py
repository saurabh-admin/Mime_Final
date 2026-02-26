"""
Quick paper trading dashboard — run anytime to check status.
Usage: python paper_check.py
"""

import sys
import json

try:
    import requests
except ImportError:
    print("Install requests: pip install requests")
    sys.exit(1)

BASE = "http://localhost:8000"


def check_server():
    try:
        r = requests.get(f"{BASE}/health", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def get_status():
    try:
        r = requests.get(f"{BASE}/paper/status", timeout=10)
        return r.json()
    except Exception as e:
        return None


def fmt_money(v):
    if v >= 0:
        return f"₹{v:+,.0f}"
    return f"₹{v:,.0f}"


def main():
    print()
    print("=" * 52)
    print("  MIME Paper Trading Dashboard")
    print("=" * 52)

    if not check_server():
        print()
        print("  ❌ Server not running!")
        print("  Start it: python main.py")
        print("  Or double-click: start_server.bat")
        print()
        return

    s = get_status()
    if not s:
        print("  ❌ Could not fetch status")
        return

    cap = s.get("capital", {})
    perf = s.get("performance", {})
    pos = s.get("positions", {})
    risk = s.get("risk", {})

    running = "🟢 RUNNING" if s.get("is_running") else "🔴 STOPPED"
    day = s.get("days_running", 0)
    target = s.get("days_target", 30)

    print(f"  Status: {running}")
    print(f"  Day: {day}/{target}")
    print(f"  Started: {s.get('start_date', 'N/A')}")
    print()

    # Capital
    print("  ── Capital ──────────────────────────────")
    print(f"  Initial:     ₹{cap.get('initial', 0):>12,.0f}")
    print(f"  Current:     ₹{cap.get('current', 0):>12,.0f}")
    print(f"  Peak:        ₹{cap.get('peak', 0):>12,.0f}")
    ret = cap.get("total_return_pct", 0)
    emoji = "📈" if ret >= 0 else "📉"
    print(f"  Total P&L:   {fmt_money(cap.get('total_pnl', 0)):>13}  ({ret:+.1f}%) {emoji}")
    print(f"    Realized:  {fmt_money(cap.get('realized_pnl', 0)):>13}")
    print(f"    Unrealized:{fmt_money(cap.get('unrealized_pnl', 0)):>13}")
    print()

    # Performance
    print("  ── Performance ──────────────────────────")
    total_t = perf.get("total_trades", 0)
    wins = perf.get("wins", 0)
    losses = perf.get("losses", 0)
    wr = perf.get("win_rate", 0)
    pf = perf.get("profit_factor", 0)
    print(f"  Trades:       {total_t}  (W: {wins}  L: {losses})")
    print(f"  Win Rate:     {wr:.1%}")
    print(f"  Profit Factor:{pf:>6.2f}")
    if wins > 0:
        print(f"  Avg Win:      {fmt_money(perf.get('avg_win', 0)):>13}")
    if losses > 0:
        print(f"  Avg Loss:     {fmt_money(-perf.get('avg_loss', 0)):>13}")
    print()

    # Positions
    print("  ── Open Positions ───────────────────────")
    open_pos = pos.get("open", 0)
    max_pos = pos.get("max_allowed", 5)
    print(f"  Slots: {open_pos}/{max_pos}")

    details = pos.get("details", [])
    if details:
        print()
        for p in details:
            sym = p.get("symbol", "").replace(".NS", "")
            upnl = p.get("unrealized_pnl", 0)
            emoji = "🟢" if upnl >= 0 else "🔴"
            entry = p.get("entry_price", 0)
            day_n = p.get("entry_day", 0)
            conf = p.get("confidence", 0)
            print(f"    {emoji} {sym:<14} {fmt_money(upnl):>10}  "
                  f"(Day {day_n}, Entry ₹{entry:,.0f}, Conf {conf:.0%})")
    else:
        print("  (no open positions)")
    print()

    # Risk
    dd = risk.get("drawdown_pct", 0)
    dd_state = risk.get("dd_recovery", {}).get("state", "NORMAL")
    sectors = risk.get("sector_exposure", {})

    print("  ── Risk ─────────────────────────────────")
    dd_emoji = "✅" if dd < 0.10 else ("⚠️" if dd < 0.20 else "🛑")
    print(f"  Drawdown:     {dd:.1%} {dd_emoji}")
    print(f"  DD State:     {dd_state}")
    if sectors:
        sec_str = ", ".join(f"{k}:{v}" for k, v in sorted(sectors.items()))
        print(f"  Sectors:      {sec_str}")
    print()

    # Go/No-Go
    if day >= 30 and total_t >= 15:
        print("  ── 30-Day Verdict ───────────────────────")
        go = True
        checks = []
        if wr >= 0.45:
            checks.append(f"  ✅ Win Rate {wr:.1%} >= 45%")
        else:
            checks.append(f"  ❌ Win Rate {wr:.1%} < 45%")
            go = False
        if pf >= 1.3:
            checks.append(f"  ✅ Profit Factor {pf:.2f} >= 1.30")
        else:
            checks.append(f"  ❌ Profit Factor {pf:.2f} < 1.30")
            go = False
        if dd < 0.15:
            checks.append(f"  ✅ Max DD {dd:.1%} < 15%")
        else:
            checks.append(f"  ❌ Max DD {dd:.1%} >= 15%")
            go = False

        for c in checks:
            print(c)
        print()
        if go:
            print("  🚀 GO — System is validated for live trading!")
        else:
            print("  ⏸️  NOT READY — Extend paper trading or investigate.")
        print()

    print("=" * 52)
    print(f"  Server: {BASE}")
    print(f"  Dashboard: {BASE}/paper/status")
    print("=" * 52)
    print()


if __name__ == "__main__":
    main()
