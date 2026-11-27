from __future__ import annotations

"""Corporate-event features (free via yfinance) — high value on event days.

Earnings, dividends and splits drive large moves. Earnings dates are announced
ahead of time, so "days to next earnings" is leakage-safe. We add proximity/recency
features that let the model anticipate event-driven volatility and post-event drift:
  - days_to_earnings   (capped 60; announced in advance)
  - earnings_soon      (1 if earnings within 5 trading days)
  - days_since_earnings(post-earnings drift window)
  - days_since_dividend(ex-dividend effect)
  - days_since_split   (recent split adjustment)
"""

from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from .utils import setup_logging

logger = setup_logging(__name__)

EVENT_COLUMNS = ["days_to_earnings", "earnings_soon", "days_since_earnings", "days_since_dividend", "days_since_split"]
CAP = 60.0


def _event_dates(symbol: str) -> dict[str, list[pd.Timestamp]]:
    t = yf.Ticker(symbol)
    def norm(idx):
        if idx is None or len(idx) == 0:
            return []
        return sorted(pd.to_datetime(idx).tz_localize(None).normalize().unique())
    try:
        ed = t.get_earnings_dates(limit=80)
        earn = norm(ed.index) if ed is not None else []
    except Exception as exc:
        logger.warning("earnings dates for %s failed: %s", symbol, exc); earn = []
    return {"earnings": earn, "dividends": norm(getattr(t, "dividends", pd.Series()).index),
            "splits": norm(getattr(t, "splits", pd.Series()).index)}


def _delta_days(dates: pd.Series, events: list[pd.Timestamp], direction: str) -> np.ndarray:
    if not events:
        return np.full(len(dates), CAP)
    ev = pd.DataFrame({"ev": pd.to_datetime(events).astype("datetime64[ns]")}).sort_values("ev")
    left = pd.DataFrame({"Date": pd.to_datetime(dates).astype("datetime64[ns]")}).reset_index(drop=True)
    order = left["Date"].argsort()
    merged = pd.merge_asof(left.iloc[order.to_numpy()].reset_index(drop=True), ev,
                           left_on="Date", right_on="ev", direction=direction)
    days = (merged["ev"] - merged["Date"]).abs().dt.days.to_numpy(dtype=float)
    out = np.empty(len(dates)); out[order.to_numpy()] = days
    return np.clip(np.nan_to_num(out, nan=CAP), 0, CAP)


def add_event_features(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    ev = _event_dates(symbol)
    dates = pd.to_datetime(df["Date"]).dt.normalize()
    df = df.copy()
    df["days_to_earnings"] = _delta_days(dates, ev["earnings"], "forward")
    df["earnings_soon"] = (df["days_to_earnings"] <= 5).astype(float)
    df["days_since_earnings"] = _delta_days(dates, ev["earnings"], "backward")
    df["days_since_dividend"] = _delta_days(dates, ev["dividends"], "backward")
    df["days_since_split"] = _delta_days(dates, ev["splits"], "backward")
    logger.info("%s events: %s earnings, %s dividends, %s splits", symbol, len(ev["earnings"]), len(ev["dividends"]), len(ev["splits"]))
    return df


if __name__ == "__main__":
    import pandas as pd
    from src.utils import get_paths, load_dataframe
    df = load_dataframe(get_paths().data_processed / "reliance_ns_featured.csv")
    out = add_event_features(df, "RELIANCE.NS")
    print(out[["Date", *EVENT_COLUMNS]].tail(8).to_string(index=False))
