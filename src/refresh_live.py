from __future__ import annotations

"""Live data refresh — up-to-today feed for the dashboard (deployment tier).

Keeps the frozen research corpus (data/processed, 2015-2025) untouched for
reproducible training/evaluation, and writes a SEPARATE live feed to data/market/
covering config start_date .. today. The dashboard prefers this live feed for the
historical charts and the real next-day forecast (fed into the already-trained
models via the training-fit scaler — no retraining).

Run:  python -m src.refresh_live
"""

from datetime import date, timedelta
from typing import Any

from .config import load_config
from .data_collection import download_stock_data
from .feature_engineering import add_technical_indicators
from .utils import ensure_directories, get_paths, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)


def refresh_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, Any]:
    prefix = slugify_symbol(symbol)
    start = config["data"]["start_date"]
    # yfinance end is exclusive; add a day so today's (or the latest) bar is included.
    end = (date.today() + timedelta(days=1)).isoformat()

    raw = download_stock_data(symbol=symbol, start=start, end=end)
    save_dataframe(raw, paths.data_market / f"{prefix}_latest_raw.csv")
    featured = add_technical_indicators(raw)
    save_dataframe(featured, paths.data_market / f"{prefix}_latest_featured.csv")

    return {
        "rows": int(len(featured)),
        "date_min": str(featured["Date"].min().date()),
        "date_max": str(featured["Date"].max().date()),
    }


def refresh_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    summary: dict[str, Any] = {"refreshed_on": date.today().isoformat(), "stocks": {}}
    for symbol in config["data"]["stocks"]:
        try:
            info = refresh_symbol(symbol, config, paths)
            summary["stocks"][symbol] = {"status": "ok", **info}
            logger.info("%s -> %s rows through %s", symbol, info["rows"], info["date_max"])
        except Exception as exc:
            summary["stocks"][symbol] = {"status": "failed", "error": str(exc)}
            logger.error("Live refresh failed for %s: %s", symbol, exc)
    save_json(summary, paths.results / "live_refresh_summary.json")
    return summary


if __name__ == "__main__":
    res = refresh_all()
    print(f"\nLive refresh on {res['refreshed_on']} (frozen corpus untouched):")
    for sym, info in res["stocks"].items():
        if info["status"] == "ok":
            print(f"  {sym:13s} {info['rows']:5d} rows  {info['date_min']} .. {info['date_max']}")
        else:
            print(f"  {sym:13s} FAILED: {info['error']}")
