from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands

from .utils import ensure_directories, get_paths, save_dataframe, save_json, save_matplotlib_figure, setup_logging, slugify_symbol

logger = setup_logging(__name__)


TECHNICAL_COLUMNS = ["SMA_20", "EMA_20", "RSI_14", "MACD", "MACD_Signal", "MACD_Hist", "BB_Upper", "BB_Middle", "BB_Lower", "ATR"]


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append classical technical indicators used in the forecasting models."""
    frame = df.copy().sort_values("Date").reset_index(drop=True)
    frame["SMA_20"] = SMAIndicator(close=frame["Close"], window=20, fillna=False).sma_indicator()
    frame["EMA_20"] = EMAIndicator(close=frame["Close"], window=20, fillna=False).ema_indicator()
    frame["RSI_14"] = RSIIndicator(close=frame["Close"], window=14, fillna=False).rsi()
    macd = MACD(close=frame["Close"], fillna=False)
    frame["MACD"] = macd.macd()
    frame["MACD_Signal"] = macd.macd_signal()
    frame["MACD_Hist"] = macd.macd_diff()
    bollinger = BollingerBands(close=frame["Close"], window=20, window_dev=2, fillna=False)
    frame["BB_Upper"] = bollinger.bollinger_hband()
    frame["BB_Middle"] = bollinger.bollinger_mavg()
    frame["BB_Lower"] = bollinger.bollinger_lband()
    frame["ATR"] = AverageTrueRange(high=frame["High"], low=frame["Low"], close=frame["Close"], window=14, fillna=False).average_true_range()
    frame = frame.dropna().reset_index(drop=True)
    return frame


def build_feature_report(df: pd.DataFrame) -> dict[str, object]:
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr(numeric_only=True)
    target_corr = {}
    if "Close" in corr.columns:
        target_corr = corr["Close"].sort_values(ascending=False).to_dict()
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "technical_columns": TECHNICAL_COLUMNS,
        "correlation_with_close": target_corr,
        "summary_statistics": numeric_df.describe().to_dict(),
    }


def save_featured_dataset(input_path: Path, output_name: str | None = None) -> Path:
    paths = ensure_directories(get_paths())
    frame = pd.read_csv(input_path)
    if "Date" in frame.columns:
        frame["Date"] = pd.to_datetime(frame["Date"])
    featured = add_technical_indicators(frame)
    file_name = output_name or f"{input_path.stem}_featured.csv"
    output_path = paths.data_processed / file_name
    save_dataframe(featured, output_path)
    save_json(build_feature_report(featured), paths.results / f"{input_path.stem}_feature_report.json")
    logger.info("Saved engineered dataset to %s", output_path)
    return output_path


def create_feature_visualizations(df: pd.DataFrame, figures_dir: Path | None = None, symbol: str | None = None) -> dict[str, Path]:
    paths = ensure_directories(get_paths())
    figures_path = figures_dir or paths.figures
    figures_path.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    prefix = f"{slugify_symbol(symbol)}_" if symbol else ""

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["Date"], df["Close"], label="Close", color="#0f4c5c")
    ax.set_title("Historical Closing Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.3)
    ax.legend()
    saved["historical_close"] = figures_path / f"{prefix}historical_close.png"
    save_matplotlib_figure(fig, saved["historical_close"])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(df["Date"], df["Volume"], color="#4f772d", alpha=0.7)
    ax.set_title("Volume Trend")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volume")
    ax.grid(True, alpha=0.3)
    saved["volume_trend"] = figures_path / f"{prefix}volume_trend.png"
    save_matplotlib_figure(fig, saved["volume_trend"])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["Date"], df["SMA_20"], label="SMA 20")
    ax.plot(df["Date"], df["EMA_20"], label="EMA 20")
    ax.set_title("SMA vs EMA")
    ax.legend()
    ax.grid(True, alpha=0.3)
    saved["sma_ema"] = figures_path / f"{prefix}sma_vs_ema.png"
    save_matplotlib_figure(fig, saved["sma_ema"])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["Date"], df["RSI_14"], color="#9b2226")
    ax.axhline(70, color="red", linestyle="--", linewidth=1)
    ax.axhline(30, color="green", linestyle="--", linewidth=1)
    ax.set_title("RSI Chart")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    saved["rsi"] = figures_path / f"{prefix}rsi_chart.png"
    save_matplotlib_figure(fig, saved["rsi"])

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["Date"], df["MACD"], label="MACD")
    ax.plot(df["Date"], df["MACD_Signal"], label="Signal")
    ax.bar(df["Date"], df["MACD_Hist"], label="Histogram", alpha=0.4)
    ax.set_title("MACD Chart")
    ax.legend()
    ax.grid(True, alpha=0.3)
    saved["macd"] = figures_path / f"{prefix}macd_chart.png"
    save_matplotlib_figure(fig, saved["macd"])

    corr = df.select_dtypes(include=[np.number]).corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    heatmap = ax.imshow(corr.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns)
    ax.set_title("Correlation Heatmap")
    fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)
    saved["correlation_heatmap"] = figures_path / f"{prefix}correlation_heatmap.png"
    save_matplotlib_figure(fig, saved["correlation_heatmap"])

    return saved
