"""
Alerts — Telegram notification support.
"""
import os
import requests
from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID


def send_telegram(message: str) -> bool:
    """Send a Telegram alert. Returns True if successful."""
    token = TELEGRAM_TOKEN
    chat_id = TELEGRAM_CHAT_ID
    if not token or not chat_id:
        return False
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        resp = requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "HTML"}, timeout=10)
        return resp.status_code == 200
    except Exception:
        return False


def format_signal_alert(signal: dict) -> str:
    """Format a signal dict into a Telegram-friendly message."""
    sym = signal.get("symbol", signal.get("index", ""))
    action = signal.get("action", signal.get("signal", "HOLD"))
    score = signal.get("score", signal.get("macro_score", 50))
    price = signal.get("close", signal.get("spot", 0))
    conf = signal.get("confidence", 0)

    return (
        f"<b>📊 MIME Signal</b>\n"
        f"<b>{sym}</b> → <b>{action}</b>\n"
        f"Score: {score} | Conf: {conf:.0%}\n"
        f"Price: ₹{price:,.2f}\n"
    )
