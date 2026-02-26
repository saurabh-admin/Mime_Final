"""
╔══════════════════════════════════════════════════════════════╗
║  Data Fetcher — Cached, validated data retrieval layer      ║
║  Handles yfinance downloads, caching, and cleaning          ║
╚══════════════════════════════════════════════════════════════╝
"""

import yfinance as yf
import pandas as pd
import numpy as np
import os
import time
import hashlib
import pickle
from datetime import datetime, timedelta
from pathlib import Path
from config import DATA_CACHE_DIR, CACHE_EXPIRY_MINUTES, ALL_SYMBOLS, YF_INDEX_MAP


class DataFetcher:
    """Centralized data fetching with disk cache and validation."""

    def __init__(self, cache_dir: str = DATA_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self._memory_cache = {}

    def _cache_key(self, symbol: str, period: str, interval: str) -> str:
        raw = f"{symbol}_{period}_{interval}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _is_cache_valid(self, cache_path: Path) -> bool:
        if not cache_path.exists():
            return False
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        return (datetime.now() - mtime) < timedelta(minutes=CACHE_EXPIRY_MINUTES)

    def fetch(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d",
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Fetch OHLCV data for a single symbol.
        Returns DataFrame with columns: Open, High, Low, Close, Volume.
        """
        key = self._cache_key(symbol, period, interval)
        cache_path = self.cache_dir / f"{key}.pkl"

        # Check memory cache first
        if use_cache and key in self._memory_cache:
            return self._memory_cache[key].copy()

        # Check disk cache
        if use_cache and self._is_cache_valid(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    df = pickle.load(f)
                self._memory_cache[key] = df
                return df.copy()
            except Exception:
                pass

        # Fetch from yfinance
        try:
            df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)
            if df.empty:
                return pd.DataFrame()

            # Flatten MultiIndex columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            # Validate required columns
            required = ["Open", "High", "Low", "Close", "Volume"]
            for col in required:
                if col not in df.columns:
                    return pd.DataFrame()

            df = df[required].dropna()

            # Cache to disk
            try:
                with open(cache_path, "wb") as f:
                    pickle.dump(df, f)
            except Exception:
                pass

            self._memory_cache[key] = df
            return df.copy()

        except Exception as e:
            print(f"[DataFetcher] Failed to fetch {symbol}: {e}")
            return pd.DataFrame()

    def fetch_index(self, index_name: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
        """Fetch index data by name (NIFTY, BANKNIFTY, etc.)."""
        symbol = YF_INDEX_MAP.get(index_name, index_name)
        return self.fetch(symbol, period, interval)

    def fetch_multiple(
        self,
        symbols: list,
        period: str = "5d",
        interval: str = "1d",
    ) -> dict:
        """Fetch data for multiple symbols. Returns {symbol: DataFrame}."""
        results = {}
        for sym in symbols:
            df = self.fetch(sym, period, interval)
            if not df.empty:
                results[sym] = df
        return results

    def get_returns(self, symbol: str, period: str = "2y") -> np.ndarray:
        """Get log returns for a symbol."""
        df = self.fetch(symbol, period)
        if df.empty or len(df) < 2:
            return np.array([])
        prices = df["Close"].values
        return np.diff(np.log(prices))

    def get_prices(self, symbol: str, period: str = "2y") -> np.ndarray:
        """Get closing prices as numpy array."""
        df = self.fetch(symbol, period)
        if df.empty:
            return np.array([])
        return df["Close"].values

    def clear_cache(self):
        """Clear all cached data."""
        for f in self.cache_dir.glob("*.pkl"):
            f.unlink()
        self._memory_cache.clear()


# Global singleton
data_fetcher = DataFetcher()
