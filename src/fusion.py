from __future__ import annotations

"""Phase 7 — news + market feature fusion (spec §14).

Aggregates FinBERT headline scores to one sentiment vector per trading day
(daily mean, spec §7) and merges them into the engineered market-feature matrix.
Sentiment columns are appended AFTER the market/indicator columns so the Close
index (and OHLC target indices) stay fixed.

Leakage safety (spec §6, §30): the sentiment attached to day T is derived only
from headlines published on day T. Sequences use the window ending at day T to
predict day T+1, so day-T news informs the T+1 forecast and never the reverse.
Trading days without any matched headline get neutral sentiment (zeros).
"""

from typing import Any

import pandas as pd

from .config import load_config
from .utils import ensure_directories, get_paths, load_dataframe, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)

# Daily sentiment feature columns appended to the market feature matrix.
SENTIMENT_COLUMNS = ["sent_positive", "sent_neutral", "sent_negative", "sentiment_score"]


def aggregate_daily_sentiment(scored: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-headline scores to one row per calendar date (daily mean)."""
    scored = scored.copy()
    scored["date"] = pd.to_datetime(scored["date"], errors="coerce")
    grouped = scored.groupby("date").agg(
        sent_positive=("positive_score", "mean"),
        sent_neutral=("neutral_score", "mean"),
        sent_negative=("negative_score", "mean"),
        sentiment_score=("sentiment_score", "mean"),
        news_count=("headline", "count"),
    ).reset_index()
    return grouped


def fuse_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, Any]:
    prefix = slugify_symbol(symbol)
    featured = load_dataframe(paths.data_processed / f"{prefix}_featured.csv")
    featured["Date"] = pd.to_datetime(featured["Date"], errors="coerce")

    scored_path = paths.data_news / f"{prefix}_news_scored.csv"
    if scored_path.exists():
        daily = aggregate_daily_sentiment(pd.read_csv(scored_path))
    else:
        daily = pd.DataFrame(columns=["date", *SENTIMENT_COLUMNS, "news_count"])

    merged = featured.merge(daily, left_on="Date", right_on="date", how="left")
    merged = merged.drop(columns=[c for c in ["date"] if c in merged.columns])
    # Trading days with no matched news -> neutral sentiment (documented imputation).
    for col in SENTIMENT_COLUMNS:
        merged[col] = merged[col].fillna(0.0)
    merged["news_count"] = merged["news_count"].fillna(0).astype(int)

    out_path = paths.data_processed / f"{prefix}_fused.csv"
    save_dataframe(merged, out_path)

    trading_days = int(len(merged))
    days_with_news = int((merged["news_count"] > 0).sum())
    return {
        "trading_days": trading_days,
        "days_with_news": days_with_news,
        "news_coverage_pct": round(100 * days_with_news / trading_days, 2) if trading_days else 0.0,
        "sentiment_columns": SENTIMENT_COLUMNS,
        "fused_path": str(out_path.relative_to(paths.root)),
    }


def fuse_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    summary: dict[str, Any] = {"sentiment_columns": SENTIMENT_COLUMNS, "stocks": {}}
    for symbol in config["data"]["stocks"]:
        info = fuse_symbol(symbol, config, paths)
        summary["stocks"][symbol] = info
        logger.info("%s -> %s/%s trading days have news (%.1f%%)", symbol, info["days_with_news"], info["trading_days"], info["news_coverage_pct"])
    save_json(summary, paths.results / "fusion_summary.json")
    return summary


if __name__ == "__main__":
    result = fuse_all()
    print("\nPhase 7 fusion (daily sentiment merged into market features):")
    print(f"{'stock':13s} {'trading_days':>12s} {'news_days':>10s} {'coverage%':>10s}")
    for sym, info in result["stocks"].items():
        print(f"{sym:13s} {info['trading_days']:12d} {info['days_with_news']:10d} {info['news_coverage_pct']:10.1f}")
