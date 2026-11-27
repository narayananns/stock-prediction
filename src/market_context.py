from __future__ import annotations

"""Market & macro context features (feature-enrichment #1, all free via yfinance).

A single stock mostly moves with its market and macro backdrop, which the OHLCV+
indicator set ignores. This adds systematic factors:
  - NIFTY 50 return        (^NSEI)   — the market the stock belongs to
  - India VIX level        (^INDIAVIX) — fear/volatility regime
  - USD/INR return         (INR=X)   — currency / FII-flow proxy
  - Crude oil return       (CL=F)    — macro input (esp. energy names like Reliance)
  - S&P 500 return LAGGED 1 (^GSPC)  — overnight global lead, lagged to avoid leakage
    (the US session for date D closes after India's D close, so we use D-1).

Same-day NIFTY/VIX/USD-INR/crude are known at the Indian close, so they are
leakage-safe for predicting the next day. Output: data/processed/<prefix>_enriched.csv.
"""

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from .config import load_config
from .utils import ensure_directories, get_paths, load_dataframe, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)

CONTEXT_TICKERS = {
    "nifty": "^NSEI", "india_vix": "^INDIAVIX", "usdinr": "INR=X", "crude": "CL=F", "sp500": "^GSPC",
    "gold": "GC=F", "dxy": "DX-Y.NYB", "us10y": "^TNX", "nikkei": "^N225", "hangseng": "^HSI",
}
# Market/macro context (downloaded) + deterministic calendar/seasonality features.
CONTEXT_COLUMNS = [
    "nifty_ret", "india_vix", "usdinr_ret", "crude_ret", "sp500_ret_lag1",
    "gold_ret_lag1", "dxy_ret_lag1", "us10y_chg_lag1", "nikkei_ret", "hangseng_ret",
    "dow_sin", "dow_cos", "month_sin", "month_cos", "is_month_end",
]


def download_context(start: str, end: str) -> pd.DataFrame:
    frames = {}
    for name, ticker in CONTEXT_TICKERS.items():
        try:
            data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
            if data.empty:
                logger.warning("No data for context %s (%s)", name, ticker); continue
            close = data["Close"]
            frames[name] = close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close
        except Exception as exc:
            logger.warning("Context %s (%s) failed: %s", name, ticker, exc)
    ctx = pd.DataFrame(frames)
    ctx.index = pd.to_datetime(ctx.index)
    out = pd.DataFrame(index=ctx.index)
    if "nifty" in ctx: out["nifty_ret"] = ctx["nifty"].pct_change()
    if "india_vix" in ctx: out["india_vix"] = ctx["india_vix"]
    if "usdinr" in ctx: out["usdinr_ret"] = ctx["usdinr"].pct_change()
    if "crude" in ctx: out["crude_ret"] = ctx["crude"].pct_change()
    # US-session / non-IST-close series: lag 1 day so they are known before the next Indian session.
    if "sp500" in ctx: out["sp500_ret_lag1"] = ctx["sp500"].pct_change().shift(1)
    if "gold" in ctx: out["gold_ret_lag1"] = ctx["gold"].pct_change().shift(1)
    if "dxy" in ctx: out["dxy_ret_lag1"] = ctx["dxy"].pct_change().shift(1)
    if "us10y" in ctx: out["us10y_chg_lag1"] = ctx["us10y"].diff().shift(1)
    # Asian markets trade in the same/earlier window as India -> same-day is leakage-safe.
    if "nikkei" in ctx: out["nikkei_ret"] = ctx["nikkei"].pct_change()
    if "hangseng" in ctx: out["hangseng_ret"] = ctx["hangseng"].pct_change()
    return out.reset_index().rename(columns={"index": "Date", ctx.index.name or "Date": "Date"})


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic seasonality features from the Date column (no download, no leakage)."""
    dow = df["Date"].dt.dayofweek
    month = df["Date"].dt.month
    df["dow_sin"] = np.sin(2 * np.pi * dow / 5)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 5)
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["is_month_end"] = df["Date"].dt.is_month_end.astype(float)
    return df


def enrich_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    start = config["data"]["start_date"]
    end = (date.today() + timedelta(days=1)).isoformat()
    ctx = download_context(start, end)
    ctx["Date"] = pd.to_datetime(ctx["Date"])
    downloaded = [c for c in CONTEXT_COLUMNS if c in ctx.columns]
    calendar_cols = ["dow_sin", "dow_cos", "month_sin", "month_cos", "is_month_end"]
    all_cols = downloaded + calendar_cols

    summary: dict[str, Any] = {"context_columns": all_cols, "stocks": {}}
    for symbol in config["data"]["stocks"]:
        prefix = slugify_symbol(symbol)
        df = load_dataframe(paths.data_processed / f"{prefix}_featured.csv")
        df["Date"] = pd.to_datetime(df["Date"])
        merged = df.merge(ctx[["Date", *downloaded]], on="Date", how="left")
        # Cross-market holidays differ; forward-fill then backfill the context, no future price used.
        merged[downloaded] = merged[downloaded].ffill().bfill()
        merged = add_calendar_features(merged)
        from .corporate_events import add_event_features, EVENT_COLUMNS  # local import (needs lxml/yfinance)
        merged = add_event_features(merged, symbol)
        full_cols = all_cols + EVENT_COLUMNS
        out_path = paths.data_processed / f"{prefix}_enriched.csv"
        save_dataframe(merged, out_path)
        summary["stocks"][symbol] = {"rows": int(len(merged)), "added": full_cols, "na_after_fill": int(merged[full_cols].isna().sum().sum())}
        logger.info("%s enriched: %s downloaded + calendar + events", symbol, len(downloaded))
    save_json(summary, paths.results / "market_context_summary.json")
    return summary


if __name__ == "__main__":
    res = enrich_all()
    print(f"\nMarket-context enrichment — added {res['context_columns']}")
    for sym, info in res["stocks"].items():
        print(f"  {sym:13s} rows {info['rows']}  NaNs after fill: {info['na_after_fill']}")
