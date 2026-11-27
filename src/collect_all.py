from __future__ import annotations

"""Phase 2 — collect real OHLCV data for all configured stocks (spec §2-4).

Reads the stock list and fixed date range from ``configs/config.yaml`` and
downloads each symbol from Yahoo Finance over 2015-01-01 .. 2025-12-31.
Writes one raw CSV + data-quality report per symbol and an aggregate summary.
No data is fabricated; symbols that fail to download are recorded, not faked.
"""

from pathlib import Path
from typing import Any

import pandas as pd

from .config import load_config
from .data_collection import collect_and_save
from .utils import ensure_directories, get_paths, load_dataframe, save_json, setup_logging

logger = setup_logging(__name__)


def collect_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    stocks = config["data"]["stocks"]
    start = config["data"]["start_date"]
    end = config["data"]["end_date"]
    paths = ensure_directories(get_paths())

    summary: dict[str, Any] = {"start": start, "end": end, "stocks": {}}
    for symbol in stocks:
        try:
            raw_path = collect_and_save(symbol, start=start, end=end)
            frame = load_dataframe(raw_path)
            summary["stocks"][symbol] = {
                "status": "ok",
                "rows": int(len(frame)),
                "date_min": str(frame["Date"].min().date()),
                "date_max": str(frame["Date"].max().date()),
                "raw_path": str(raw_path.relative_to(paths.root)),
            }
            logger.info("%s -> %s rows (%s .. %s)", symbol, len(frame), frame["Date"].min().date(), frame["Date"].max().date())
        except Exception as exc:  # record real failures, never fabricate
            summary["stocks"][symbol] = {"status": "failed", "error": str(exc)}
            logger.error("Failed to collect %s: %s", symbol, exc)

    summary_path = paths.results / "collection_summary.json"
    save_json(summary, summary_path)
    logger.info("Saved collection summary to %s", summary_path)
    return summary


if __name__ == "__main__":
    result = collect_all()
    ok = sum(1 for s in result["stocks"].values() if s["status"] == "ok")
    print(f"\nCollected {ok}/{len(result['stocks'])} stocks over {result['start']} .. {result['end']}")
    for sym, info in result["stocks"].items():
        if info["status"] == "ok":
            print(f"  {sym:14s} {info['rows']:5d} rows  {info['date_min']} .. {info['date_max']}")
        else:
            print(f"  {sym:14s} FAILED: {info['error']}")
