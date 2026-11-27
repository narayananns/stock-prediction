from __future__ import annotations

"""Phase 5 — financial-news collection (spec §6-7).

Source: Kaggle "Times of India" headlines archive (therohk/india-headlines-news-dataset,
CC0-licensed, 2001-2023). Chosen because GDELT and Harvard Dataverse are unreachable
in this environment (see PROJECT_PLAN.md §4). Real dated headlines only — never fabricated.

For each configured stock we filter the archive by case-insensitive keyword patterns,
producing a per-stock news CSV with the schema required by spec §7. FinBERT sentiment
columns are added later in Phase 6 (src/sentiment.py); this phase fills headline/date/source.

Setup: requires a Kaggle API token. Set the env var ``KAGGLE_API_TOKEN`` (new-style
KGAT token) or place ``~/.kaggle/access_token`` / ``~/.kaggle/kaggle.json``.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd

from .config import load_config
from .utils import ensure_directories, get_paths, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)


def _raw_cache_path(config: dict[str, Any], paths) -> Path:
    """Location of the (large) raw archive CSV. Kept outside the repo tree."""
    override = os.environ.get("NEWS_RAW_CSV")
    if override:
        return Path(override)
    return paths.data_news / config["news"]["raw_filename"]


def ensure_raw_archive(config: dict[str, Any], paths) -> Path:
    """Return the raw archive CSV path, downloading from Kaggle if absent."""
    raw_path = _raw_cache_path(config, paths)
    if raw_path.exists():
        logger.info("Using cached news archive: %s", raw_path)
        return raw_path

    dataset = config["news"]["kaggle_dataset"]
    logger.info("Downloading news archive %s from Kaggle ...", dataset)
    import kaggle  # imported lazily so the rest of the pipeline never needs Kaggle

    kaggle.api.authenticate()
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    kaggle.api.dataset_download_files(dataset, path=str(raw_path.parent), unzip=True)
    if not raw_path.exists():
        raise FileNotFoundError(f"Expected {raw_path} after Kaggle download; check raw_filename in config")
    return raw_path


def collect_news(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    raw_path = ensure_raw_archive(config, paths)

    logger.info("Loading raw archive (%s) ...", raw_path.name)
    archive = pd.read_csv(raw_path)
    archive["date"] = pd.to_datetime(archive["publish_date"].astype(str), format="%Y%m%d", errors="coerce")
    archive = archive.dropna(subset=["date"])

    start = pd.Timestamp(config["data"]["start_date"])
    end = pd.Timestamp(config["data"]["end_date"])
    archive = archive[(archive["date"] >= start) & (archive["date"] <= end)]
    text = archive["headline_text"].astype(str)
    text_lower = text.str.lower()

    source_name = config["news"]["source_name"]
    keywords = config["news"]["keywords"]
    summary: dict[str, Any] = {"source": source_name, "kaggle_dataset": config["news"]["kaggle_dataset"], "stocks": {}}

    for symbol in config["data"]["stocks"]:
        pattern = keywords[symbol]
        mask = text_lower.str.contains(pattern, regex=True, na=False)
        sub = archive[mask].copy()
        out = pd.DataFrame({
            "date": sub["date"].dt.strftime("%Y-%m-%d"),
            "stock_symbol": symbol,
            "headline": sub["headline_text"].astype(str).str.strip(),
            "source": source_name,
        }).drop_duplicates(subset=["date", "headline"]).sort_values("date").reset_index(drop=True)

        prefix = slugify_symbol(symbol)
        out_path = paths.data_news / f"{prefix}_news.csv"
        save_dataframe(out, out_path)
        summary["stocks"][symbol] = {
            "headlines": int(len(out)),
            "news_days": int(out["date"].nunique()),
            "first": out["date"].min() if len(out) else None,
            "last": out["date"].max() if len(out) else None,
            "pattern": pattern,
            "path": str(out_path.relative_to(paths.root)),
        }
        logger.info("%s -> %s headlines across %s days", symbol, len(out), out["date"].nunique())

    save_json(summary, paths.results / "news_collection_summary.json")
    return summary


if __name__ == "__main__":
    result = collect_news()
    print(f"\nPhase 5 news collection (source: {result['source']}):")
    print(f"{'stock':13s} {'headlines':>9s} {'days':>6s}  {'first':>10s} .. {'last':>10s}")
    for sym, info in result["stocks"].items():
        print(f"{sym:13s} {info['headlines']:9d} {info['news_days']:6d}  {info['first']} .. {info['last']}")
