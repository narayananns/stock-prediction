from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from .utils import build_feature_summary, ensure_directories, get_paths, save_dataframe, save_json, safe_date_sort, setup_logging


REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
DEFAULT_SYMBOL = "RELIANCE.NS"
DEFAULT_PERIOD = "10y"

logger = setup_logging(__name__)


def download_stock_data(
    symbol: str = DEFAULT_SYMBOL,
    period: str = DEFAULT_PERIOD,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Download historical OHLCV data from Yahoo Finance.

    When ``start``/``end`` are provided a fixed calendar range is downloaded
    (spec §3: 2015-01-01 to 2025-12-31); otherwise the rolling ``period`` is used.
    """
    if start or end:
        logger.info("Downloading stock data for %s over range %s to %s", symbol, start, end)
        frame = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=False)
    else:
        logger.info("Downloading stock data for %s over period %s", symbol, period)
        frame = yf.download(symbol, period=period, progress=False, auto_adjust=False)
    if frame.empty:
        raise ValueError(f"No data returned for symbol: {symbol}")

    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [column[0] if isinstance(column, tuple) else column for column in frame.columns]

    frame = frame.reset_index()
    if "Date" not in frame.columns:
        first_column = frame.columns[0]
        frame = frame.rename(columns={first_column: "Date"})
    frame = frame.rename(columns={"Adj Close": "Adj_Close"})
    frame = safe_date_sort(frame)
    frame = handle_missing_values(frame)
    frame = validate_ohlcv(frame)
    frame = remove_duplicates(frame)
    return frame


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing market data in a conservative, time-series-safe way."""
    frame = df.copy().sort_values("Date").reset_index(drop=True)
    numeric_columns = [column for column in REQUIRED_COLUMNS if column in frame.columns]

    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if "Volume" in frame.columns:
        frame["Volume"] = frame["Volume"].interpolate(method="linear", limit_direction="both")

    for column in [column for column in ["Open", "High", "Low", "Close"] if column in frame.columns]:
        frame[column] = frame[column].interpolate(method="linear", limit_direction="both")

    frame[numeric_columns] = frame[numeric_columns].ffill().bfill()
    frame = frame.dropna(subset=["Date"])
    return frame


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "Date" not in df.columns:
        raise ValueError("Missing required Date column")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[REQUIRED_COLUMNS].isna().all(axis=None):
        raise ValueError("All OHLCV values are invalid after conversion")
    return df.dropna(subset=REQUIRED_COLUMNS)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=["Date"], keep="first").copy()
    after = len(df)
    logger.info("Removed %s duplicate rows", before - after)
    return df.sort_values("Date").reset_index(drop=True)


def build_quality_report(df: pd.DataFrame, symbol: str) -> dict[str, Any]:
    report = build_feature_summary(df, target_column="Close")
    report["symbol"] = symbol
    report["date_range"] = {
        "start": str(df["Date"].min()),
        "end": str(df["Date"].max()),
    }
    report["rows_after_cleaning"] = int(len(df))
    return report


def collect_and_save(
    symbol: str = DEFAULT_SYMBOL,
    period: str = DEFAULT_PERIOD,
    output_name: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> Path:
    paths = ensure_directories(get_paths())
    frame = download_stock_data(symbol=symbol, period=period, start=start, end=end)
    file_name = output_name or f"{symbol.replace('.', '_').lower()}_raw.csv"
    raw_path = paths.data_raw / file_name
    save_dataframe(frame, raw_path)
    save_json(build_quality_report(frame, symbol), paths.results / f"{symbol.replace('.', '_').lower()}_data_quality_report.json")
    logger.info("Saved raw data to %s", raw_path)
    return raw_path


if __name__ == "__main__":
    collect_and_save()
