"""
MIME Trading System - Logging Configuration
============================================
Structured logging with file rotation, console output, and trade-specific logs.
Critical for live trading - every signal, order, and error must be traceable.
"""

import os
import sys
import logging
import json
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from pathlib import Path


# ============================================
# LOG DIRECTORIES
# ============================================
LOG_DIR = Path(os.getenv("MIME_LOG_DIR", "logs"))
LOG_DIR.mkdir(exist_ok=True)

TRADE_LOG_DIR = LOG_DIR / "trades"
SIGNAL_LOG_DIR = LOG_DIR / "signals"
ERROR_LOG_DIR = LOG_DIR / "errors"
AUDIT_LOG_DIR = LOG_DIR / "audit"

for d in [TRADE_LOG_DIR, SIGNAL_LOG_DIR, ERROR_LOG_DIR, AUDIT_LOG_DIR]:
    d.mkdir(exist_ok=True)


# ============================================
# CUSTOM FORMATTERS
# ============================================
class JSONFormatter(logging.Formatter):
    """JSON formatter for structured log ingestion (ELK, CloudWatch, etc.)"""

    def format(self, record):
        log_data = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        if hasattr(record, "trade_id"):
            log_data["trade_id"] = record.trade_id
        if hasattr(record, "symbol"):
            log_data["symbol"] = record.symbol
        if hasattr(record, "signal_type"):
            log_data["signal_type"] = record.signal_type
        if hasattr(record, "pnl"):
            log_data["pnl"] = record.pnl
        if record.exc_info and record.exc_info[0]:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)


CONSOLE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s"
FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(funcName)-20s | L%(lineno)d | %(message)s"
TRADE_FORMAT = "%(asctime)s | %(levelname)-8s | TRADE | %(message)s"


# ============================================
# SETUP FUNCTIONS
# ============================================
def get_console_handler(level=logging.INFO):
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(CONSOLE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    return handler


def get_file_handler(filename, log_dir=LOG_DIR, max_bytes=50_000_000, backup_count=10, level=logging.DEBUG):
    handler = RotatingFileHandler(
        log_dir / filename, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(FILE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    return handler


def get_json_handler(filename, log_dir=LOG_DIR, max_bytes=50_000_000, backup_count=10):
    handler = RotatingFileHandler(
        log_dir / filename, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8",
    )
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(JSONFormatter())
    return handler


def get_daily_handler(filename, log_dir=LOG_DIR, backup_count=90, level=logging.INFO):
    handler = TimedRotatingFileHandler(
        log_dir / filename, when="midnight", interval=1, backupCount=backup_count, encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(FILE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    return handler


def get_error_handler():
    handler = RotatingFileHandler(
        ERROR_LOG_DIR / "errors.log", maxBytes=20_000_000, backupCount=20, encoding="utf-8",
    )
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter(FILE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    return handler


# ============================================
# LOGGER FACTORY
# ============================================
def setup_logger(name: str, level=logging.DEBUG) -> logging.Logger:
    """
    Create a logger with console + file + error handlers.
    Usage:
        from logging_config import setup_logger
        logger = setup_logger(__name__)
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.handlers:
        return logger
    logger.addHandler(get_console_handler())
    logger.addHandler(get_file_handler("mime_system.log"))
    logger.addHandler(get_json_handler("mime_system.json"))
    logger.addHandler(get_error_handler())
    return logger


def setup_trade_logger() -> logging.Logger:
    logger = logging.getLogger("mime.trades")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger
    logger.addHandler(get_console_handler())
    logger.addHandler(get_daily_handler("trades.log", log_dir=TRADE_LOG_DIR, backup_count=365))
    logger.addHandler(get_json_handler("trades.json", log_dir=TRADE_LOG_DIR))
    logger.addHandler(get_error_handler())
    return logger


def setup_signal_logger() -> logging.Logger:
    logger = logging.getLogger("mime.signals")
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger
    logger.addHandler(get_file_handler("signals.log", log_dir=SIGNAL_LOG_DIR))
    logger.addHandler(get_json_handler("signals.json", log_dir=SIGNAL_LOG_DIR))
    return logger


def setup_audit_logger() -> logging.Logger:
    logger = logging.getLogger("mime.audit")
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    logger.addHandler(get_daily_handler("audit.log", log_dir=AUDIT_LOG_DIR, backup_count=365))
    logger.addHandler(get_json_handler("audit.json", log_dir=AUDIT_LOG_DIR))
    return logger


# Pre-configured loggers
system_logger = setup_logger("mime.system")
trade_logger = setup_trade_logger()
signal_logger = setup_signal_logger()
audit_logger = setup_audit_logger()


def get_module_logger(module_name: str) -> logging.Logger:
    """Get a pre-configured logger for any MIME module."""
    return setup_logger(f"mime.{module_name}")
