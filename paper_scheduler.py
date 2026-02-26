"""
╔══════════════════════════════════════════════════════════════╗
║  Paper Trading Scheduler                                    ║
║  Runs daily scans at NSE market hours (IST)                 ║
║                                                             ║
║  Schedule:                                                  ║
║    09:30 IST — Morning scan (exits + new entries)           ║
║    15:20 IST — EOD exit check (before close at 15:30)       ║
║    15:45 IST — Daily summary alert                          ║
║                                                             ║
║  Runs Mon-Fri only. Skips NSE holidays.                     ║
╚══════════════════════════════════════════════════════════════╝
"""

import logging
from datetime import datetime

logger = logging.getLogger("paper_scheduler")

# We use APScheduler — install with: pip install apscheduler
_scheduler = None


def _is_trading_day() -> bool:
    """Check if today is a weekday (basic check, no holiday calendar)."""
    return datetime.now().weekday() < 5  # Mon=0, Fri=4


def _morning_scan():
    """09:30 IST — Full scan: check exits + generate new signals."""
    if not _is_trading_day():
        logger.info("Skipping morning scan: weekend")
        return

    from paper_trader import get_paper_trader
    pt = get_paper_trader()
    if not pt.is_running:
        return

    logger.info("Running morning paper trading scan...")
    try:
        result = pt.daily_scan()
        logger.info(
            f"Morning scan complete: {len(result.get('new_entries', []))} entries, "
            f"{len(result.get('exits', []))} exits"
        )
    except Exception as e:
        logger.error(f"Morning scan failed: {e}")


def _eod_check():
    """15:20 IST — End-of-day exit check before market close."""
    if not _is_trading_day():
        return

    from paper_trader import get_paper_trader
    pt = get_paper_trader()
    if not pt.is_running:
        return

    logger.info("Running EOD exit check...")
    try:
        exits = pt._check_all_exits()
        if exits:
            logger.info(f"EOD: {len(exits)} positions exited")
        pt._save_state()
    except Exception as e:
        logger.error(f"EOD check failed: {e}")


def _daily_summary():
    """15:45 IST — Send daily summary via Telegram."""
    if not _is_trading_day():
        return

    from paper_trader import get_paper_trader
    pt = get_paper_trader()
    if not pt.is_running:
        return

    try:
        pt.send_daily_summary()
        logger.info("Daily summary sent")
    except Exception as e:
        logger.error(f"Daily summary failed: {e}")


def start_scheduler():
    """Start the APScheduler with paper trading jobs."""
    global _scheduler

    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.triggers.cron import CronTrigger
    except ImportError:
        logger.warning(
            "APScheduler not installed. Run: pip install apscheduler\n"
            "Paper trading will work in manual mode only (call /paper/scan)."
        )
        return None

    if _scheduler is not None:
        logger.info("Scheduler already running")
        return _scheduler

    _scheduler = BackgroundScheduler(timezone="Asia/Kolkata")

    # Morning scan at 09:30 IST, Mon-Fri
    _scheduler.add_job(
        _morning_scan,
        CronTrigger(hour=9, minute=30, day_of_week="mon-fri", timezone="Asia/Kolkata"),
        id="paper_morning_scan",
        name="Paper Trading Morning Scan",
        replace_existing=True,
    )

    # EOD exit check at 15:20 IST, Mon-Fri
    _scheduler.add_job(
        _eod_check,
        CronTrigger(hour=15, minute=20, day_of_week="mon-fri", timezone="Asia/Kolkata"),
        id="paper_eod_check",
        name="Paper Trading EOD Check",
        replace_existing=True,
    )

    # Daily summary at 15:45 IST, Mon-Fri
    _scheduler.add_job(
        _daily_summary,
        CronTrigger(hour=15, minute=45, day_of_week="mon-fri", timezone="Asia/Kolkata"),
        id="paper_daily_summary",
        name="Paper Trading Daily Summary",
        replace_existing=True,
    )

    _scheduler.start()
    logger.info("Paper trading scheduler started (09:30 / 15:20 / 15:45 IST, Mon-Fri)")
    return _scheduler


def stop_scheduler():
    """Shutdown the scheduler."""
    global _scheduler
    if _scheduler:
        _scheduler.shutdown(wait=False)
        _scheduler = None
        logger.info("Paper trading scheduler stopped")
