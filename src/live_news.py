from __future__ import annotations

"""Live news feed (current headlines + FinBERT sentiment) for the dashboard.

The training news comes from a static Kaggle archive that ends mid-2023, so it
cannot show *current* headlines. This module pulls recent headlines per stock
from Yahoo Finance (free, up to today), scores them with the same FinBERT model,
and writes data/news/<prefix>_live_news.csv. The dashboard prefers this live file
for the "Financial News" panel; the historical archive is kept for the long-run
sentiment analysis. Run:  python -m src.live_news
"""

from datetime import date
from typing import Any

import pandas as pd
import yfinance as yf

from .config import load_config
from .sentiment import score_headlines
from .utils import ensure_directories, get_paths, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)


def fetch_recent(symbol: str) -> pd.DataFrame:
    items = yf.Ticker(symbol).news or []
    rows = []
    for n in items:
        c = n.get("content", n)
        title = c.get("title")
        if not title:
            continue
        raw_date = c.get("pubDate") or c.get("displayTime") or ""
        prov = c.get("provider") or {}
        source = prov.get("displayName") if isinstance(prov, dict) else (c.get("publisher") or "Yahoo Finance")
        rows.append({"date": str(raw_date)[:10], "stock_symbol": symbol, "headline": title.strip(), "source": source or "Yahoo Finance"})
    return pd.DataFrame(rows).drop_duplicates(subset=["headline"])


def refresh_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    model_name = config["news"]["finbert_model"]
    summary: dict[str, Any] = {"refreshed_on": date.today().isoformat(), "stocks": {}}
    for symbol in config["data"]["stocks"]:
        prefix = slugify_symbol(symbol)
        try:
            df = fetch_recent(symbol)
            if df.empty:
                summary["stocks"][symbol] = {"status": "no_news", "headlines": 0}
                continue
            scored = score_headlines(df["headline"].tolist(), model_name)
            out = pd.concat([df.reset_index(drop=True), scored], axis=1).sort_values("date")
            save_dataframe(out, paths.data_news / f"{prefix}_live_news.csv")
            summary["stocks"][symbol] = {"status": "ok", "headlines": int(len(out)),
                                         "latest": out["date"].max(), "mean_sentiment": round(float(out["sentiment_score"].mean()), 3)}
            logger.info("%s live news: %s headlines through %s", symbol, len(out), out["date"].max())
        except Exception as exc:
            summary["stocks"][symbol] = {"status": "failed", "error": str(exc)}
            logger.error("live news for %s failed: %s", symbol, exc)
    save_json(summary, paths.results / "live_news_summary.json")
    return summary


if __name__ == "__main__":
    res = refresh_all()
    print(f"\nLive news refreshed {res['refreshed_on']} (current headlines + FinBERT):")
    for sym, info in res["stocks"].items():
        if info.get("status") == "ok":
            print(f"  {sym:13s} {info['headlines']:3d} headlines  latest {info['latest']}  mean sentiment {info['mean_sentiment']:+.2f}")
        else:
            print(f"  {sym:13s} {info.get('status')}")
