from __future__ import annotations

"""Phases 9-12 — train LSTM, GRU, Transformer, Hybrid on the real feature set.

Sources the Phase 3/4 featured datasets (2015-2025, 15 features) for every
configured stock, trains all four models with the config hyperparameters and a
fixed seed, evaluates on the held-out chronological test set, and writes real
per-stock evaluation reports + a comparison table. No results are fabricated.
"""

from typing import Any

import pandas as pd

from .config import apply_seed, load_config
from .evaluation import build_comparison_table, evaluate_multioutput, save_comparison_artifacts, save_evaluation_report
from .preprocessing import prepare_dataset
from .train_lstm import train_lstm
from .train_gru import train_gru
from .train_transformer import train_transformer
from .train_hybrid import train_hybrid
from .inference import load_forecasting_model
from .utils import (
    ensure_directories,
    get_paths,
    load_dataframe,
    save_json,
    setup_logging,
    slugify_symbol,
)

logger = setup_logging(__name__)

MODEL_TRAINERS = {
    "LSTM": train_lstm,
    "GRU": train_gru,
    "Transformer": train_transformer,
    "Hybrid": train_hybrid,
}

PRIMARY_TARGET = "Close"  # the paper's headline target used for model ranking


def train_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, dict[str, dict[str, float]]]:
    prefix = slugify_symbol(symbol)
    featured_path = paths.data_processed / f"{prefix}_featured.csv"
    featured = load_dataframe(featured_path)
    artifacts = prepare_dataset(
        featured,
        feature_columns=config["indicators"]["feature_columns"],
        lookback=config["preprocessing"]["lookback"],
        train_ratio=config["preprocessing"]["train_ratio"],
        symbol=symbol,
        target_columns=config["preprocessing"].get("target_columns"),
    )
    epochs = config["training"]["epochs"]
    batch_size = config["training"]["batch_size"]

    # results[model] = {target_column: {MAE, RMSE, MAPE, R2}}
    results: dict[str, dict[str, dict[str, float]]] = {}
    for model_name, trainer in MODEL_TRAINERS.items():
        logger.info("[%s] training %s", symbol, model_name)
        trainer(artifacts, epochs=epochs, batch_size=batch_size)
        model = load_forecasting_model(prefix, model_name)
        results[model_name] = evaluate_multioutput(model, artifacts, plot_prefix=model_name)
        close = results[model_name][PRIMARY_TARGET]
        logger.info("[%s] %s -> Close RMSE %.2f R2 %.3f", symbol, model_name, close["RMSE"], close["R2"])

    # Rank/compare on the primary target (Close).
    close_only = {m: res[PRIMARY_TARGET] for m, res in results.items()}
    comparison = build_comparison_table(close_only)
    save_comparison_artifacts(comparison, prefix=prefix)
    save_evaluation_report(results, prefix=prefix)
    return results


def train_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    apply_seed(config)
    paths = ensure_directories(get_paths())

    all_results: dict[str, Any] = {}
    for symbol in config["data"]["stocks"]:
        all_results[symbol] = train_symbol(symbol, config, paths)

    save_json(all_results, paths.results / "all_stocks_baseline_results.json")
    return all_results


if __name__ == "__main__":
    res = train_all()
    print("\n=== Baseline training complete (real test-set metrics, next-day OHLC) ===")
    for sym, models in res.items():
        print(f"\n{sym}  [showing primary target: {PRIMARY_TARGET}]")
        print(f"  {'Model':12s} {'RMSE':>9s} {'MAE':>9s} {'MAPE%':>7s} {'R2':>7s}")
        for m, per_target in models.items():
            met = per_target[PRIMARY_TARGET]
            print(f"  {m:12s} {met['RMSE']:9.2f} {met['MAE']:9.2f} {met['MAPE']:7.2f} {met['R2']:7.3f}")
