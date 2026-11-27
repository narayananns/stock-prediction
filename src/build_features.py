from __future__ import annotations

"""Phase 3 + 4 — preprocessing and technical-indicator engineering (spec §5, §8).

For each configured stock:
  Phase 3: load raw CSV, clean/sort/validate (already done at collection),
           then run the leakage-safe preprocessing (train-only scaler fit,
           chronological 80/20 split, 60-day sliding windows).
  Phase 4: engineer the 6 technical-indicator families before scaling.

Writes: processed featured CSV, per-stock feature report, scaler, and a
consolidated feature-build summary. Reports only real, measured counts.
"""

from pathlib import Path
from typing import Any

from .config import apply_seed, load_config
from .feature_engineering import add_technical_indicators, build_feature_report
from .preprocessing import prepare_dataset
from .utils import (
    ensure_directories,
    get_paths,
    load_dataframe,
    save_dataframe,
    save_json,
    setup_logging,
    slugify_symbol,
)

logger = setup_logging(__name__)


def build_for_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, Any]:
    prefix = slugify_symbol(symbol)
    raw_path = paths.data_raw / f"{prefix}_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data missing for {symbol}: {raw_path} (run Phase 2 first)")

    raw_df = load_dataframe(raw_path)
    raw_rows = int(len(raw_df))

    # Phase 4 — technical indicators (drops warm-up NaN rows).
    featured = add_technical_indicators(raw_df)
    featured_rows = int(len(featured))

    featured_path = paths.data_processed / f"{prefix}_featured.csv"
    save_dataframe(featured, featured_path)
    save_json(build_feature_report(featured), paths.results / f"{prefix}_feature_report.json")

    # Phase 3 — leakage-safe preprocessing + sequence generation.
    feature_columns = config["indicators"]["feature_columns"]
    lookback = config["preprocessing"]["lookback"]
    train_ratio = config["preprocessing"]["train_ratio"]
    artifacts = prepare_dataset(
        featured,
        feature_columns=feature_columns,
        lookback=lookback,
        train_ratio=train_ratio,
        symbol=symbol,
    )

    return {
        "status": "ok",
        "raw_rows": raw_rows,
        "featured_rows": featured_rows,
        "dropped_warmup_rows": raw_rows - featured_rows,
        "feature_count": len(feature_columns),
        "train_sequences": int(artifacts.x_train.shape[0]),
        "test_sequences": int(artifacts.x_test.shape[0]),
        "sequence_shape": [int(artifacts.x_train.shape[1]), int(artifacts.x_train.shape[2])],
        "split_index": int(artifacts.split_index),
        "featured_path": str(featured_path.relative_to(paths.root)),
    }


def build_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    apply_seed(config)
    paths = ensure_directories(get_paths())

    summary: dict[str, Any] = {"stocks": {}}
    for symbol in config["data"]["stocks"]:
        try:
            summary["stocks"][symbol] = build_for_symbol(symbol, config, paths)
            info = summary["stocks"][symbol]
            logger.info(
                "%s -> featured %s rows, %s train / %s test seqs, shape %s",
                symbol, info["featured_rows"], info["train_sequences"], info["test_sequences"], info["sequence_shape"],
            )
        except Exception as exc:
            summary["stocks"][symbol] = {"status": "failed", "error": str(exc)}
            logger.error("Feature build failed for %s: %s", symbol, exc)

    save_json(summary, paths.results / "feature_build_summary.json")
    return summary


if __name__ == "__main__":
    result = build_all()
    print("\nPhase 3+4 feature build:")
    print(f"{'Stock':14s} {'raw':>5s} {'feat':>5s} {'train':>6s} {'test':>5s}  shape")
    for sym, info in result["stocks"].items():
        if info["status"] == "ok":
            print(f"{sym:14s} {info['raw_rows']:5d} {info['featured_rows']:5d} "
                  f"{info['train_sequences']:6d} {info['test_sequences']:5d}  {info['sequence_shape']}")
        else:
            print(f"{sym:14s} FAILED: {info['error']}")
