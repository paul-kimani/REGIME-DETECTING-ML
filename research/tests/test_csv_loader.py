from __future__ import annotations

import pandas as pd
import pytest

from core.data.csv_loader import load_bars, load_symbol


def _write(tmp_path, name, rows):
    pd.DataFrame(rows).to_csv(tmp_path / name, index=False)


def test_load_bars_sorts_dedupes_and_filters(tmp_path):
    _write(tmp_path, "XAUUSD_M15.csv", {
        "timestamp": ["2024-01-01T00:30:00Z", "2024-01-01T00:00:00Z",
                      "2024-01-01T00:15:00Z", "2024-01-01T00:15:00Z"],
        "open": [1, 2, 3, 3], "high": [1, 2, 3, 3], "low": [1, 2, 3, 3],
        "close": [1, 2, 3, 3], "volume": [10, 20, 30, 30],
    })
    df = load_bars("xauusd", "m15", data_dir=tmp_path,
                   end=pd.Timestamp("2024-01-01T00:15:00Z").to_pydatetime())
    assert list(df["close"]) == [2, 3]
    assert str(df["timestamp"].dt.tz) == "UTC"


def test_missing_file_and_columns(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bars("EURUSD", "H1", data_dir=tmp_path)
    _write(tmp_path, "EURUSD_H1.csv", {"timestamp": ["2024-01-01"], "close": [1.1]})
    with pytest.raises(ValueError):
        load_bars("EURUSD", "H1", data_dir=tmp_path)


def test_load_symbol_skips_missing_timeframes(tmp_path):
    _write(tmp_path, "XAUUSD_H4.csv", {
        "timestamp": ["2024-01-01T00:00:00Z"], "open": [1], "high": [1],
        "low": [1], "close": [1], "volume": [1],
    })
    assert list(load_symbol("XAUUSD", data_dir=tmp_path)) == ["H4"]
