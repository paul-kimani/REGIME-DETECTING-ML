"""Load OHLCV bars exported from cTrader by the BarExporter cBot.

Each file is named ``{SYMBOL}_{TIMEFRAME}.csv`` (for example ``XAUUSD_M15.csv``)
and has the columns ``timestamp,open,high,low,close,volume`` with UTC
timestamps in ISO format. Training and backtesting read the same files, so the
features the HMM learns on match what the cBot computes live.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

DATA_DIR: Path = Path(__file__).resolve().parents[2] / "data"

_REQUIRED_COLS = ["timestamp", "open", "high", "low", "close", "volume"]


def csv_path(symbol: str, timeframe: str, data_dir: Optional[Path] = None) -> Path:
    """Return the expected CSV path for *symbol* and *timeframe*."""
    return Path(data_dir or DATA_DIR) / f"{symbol.upper()}_{timeframe.upper()}.csv"


def load_bars(
    symbol: str,
    timeframe: str,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    data_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Load one symbol/timeframe CSV as a DataFrame sorted by time.

    Raises FileNotFoundError when the export is missing and ValueError when
    a required column is absent.
    """
    path = csv_path(symbol, timeframe, data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No bar export at {path}. Run the BarExporter cBot for "
            f"{symbol} {timeframe} and copy the CSV here."
        )

    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in _REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates("timestamp")

    if start is not None:
        df = df[df["timestamp"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["timestamp"] <= pd.Timestamp(end)]

    return df[_REQUIRED_COLS].reset_index(drop=True)


def load_symbol(
    symbol: str,
    timeframes: tuple[str, ...] = ("M15", "H1", "H4"),
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    data_dir: Optional[Path] = None,
) -> dict[str, pd.DataFrame]:
    """Load every available timeframe for *symbol*; missing files are skipped."""
    out: dict[str, pd.DataFrame] = {}
    for tf in timeframes:
        try:
            out[tf] = load_bars(symbol, tf, start, end, data_dir)
        except FileNotFoundError:
            continue
    return out
