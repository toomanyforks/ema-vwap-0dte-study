"""Stub: return 1-minute OHLCV bars for a ticker between two ISO dates.

Implement `load()` against whatever source you have. It must return a pandas
DataFrame with columns [open, high, low, close, volume] indexed by a tz-naive
DatetimeIndex in US/Eastern wall-clock time. Example using yfinance (1m history
is limited to ~30 days, shown only to define the contract):
"""
import pandas as pd


def load(ticker: str, start: str, end: str) -> pd.DataFrame:
    raise NotImplementedError(
        "Provide 1-minute OHLCV bars (open,high,low,close,volume), "
        "DatetimeIndex in ET. See module docstring.")
