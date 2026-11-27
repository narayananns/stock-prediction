from __future__ import annotations

"""Phase 13 — Hybrid LSTM-Transformer + FinBERT, the extended proposed model (spec §13-14).

This is the Hybrid architecture trained on the FUSED feature matrix (OHLCV +
technical indicators + daily FinBERT sentiment). Fusion is feature-level: the four
daily sentiment columns are concatenated onto the market/indicator features before
the 60-day windowing, so self-attention sees price, indicator and sentiment context
jointly. Close/OHLC target indices are unchanged (sentiment appended at the end).
"""

from typing import Any

from .config import apply_seed, load_config
from .evaluation import evaluate_multioutput, save_evaluation_report
from .fusion import SENTIMENT_COLUMNS
from .model_utils import save_model_summary, train_and_save_model
from .preprocessing import prepare_dataset
from .train_hybrid import build_hybrid_model
from .inference import load_forecasting_model
from .utils import ensure_directories, get_paths, load_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)

MODEL_TAG = "hybrid_finbert"


def train_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, dict[str, float]]:
    prefix = slugify_symbol(symbol)
    fused = load_dataframe(paths.data_processed / f"{prefix}_fused.csv")
    feature_columns = list(config["indicators"]["feature_columns"]) + SENTIMENT_COLUMNS

    artifacts = prepare_dataset(
        fused,
        feature_columns=feature_columns,
        lookback=config["preprocessing"]["lookback"],
        train_ratio=config["preprocessing"]["train_ratio"],
        symbol=symbol,
        scaler_name="fused_scaler.joblib",
        target_columns=config["preprocessing"].get("target_columns"),
    )
    model = build_hybrid_model((artifacts.x_train.shape[1], artifacts.x_train.shape[2]), n_outputs=len(artifacts.target_columns))
    save_model_summary(model, f"{prefix}_{MODEL_TAG}_model_summary.txt")
    train_and_save_model(
        model,
        artifacts.x_train, artifacts.y_train, artifacts.x_test, artifacts.y_test,
        model_name=f"{prefix}_{MODEL_TAG}_model",
        epochs=config["training"]["epochs"],
        batch_size=config["training"]["batch_size"],
    )
    model = load_forecasting_model(prefix, MODEL_TAG)  # reload best-weights checkpoint
    metrics = evaluate_multioutput(model, artifacts, plot_prefix=MODEL_TAG)
    close = metrics["Close"]
    logger.info("[%s] Hybrid+FinBERT -> Close RMSE %.2f R2 %.3f (features=%s)", symbol, close["RMSE"], close["R2"], artifacts.x_train.shape[2])
    save_evaluation_report({MODEL_TAG: metrics}, prefix=f"{prefix}_hybrid_finbert")
    return metrics


def train_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    apply_seed(config)
    paths = ensure_directories(get_paths())
    results: dict[str, Any] = {}
    for symbol in config["data"]["stocks"]:
        results[symbol] = train_symbol(symbol, config, paths)
    save_json(results, paths.results / "hybrid_finbert_results.json")
    return results


if __name__ == "__main__":
    res = train_all()
    print("\n=== Phase 13: Hybrid + FinBERT (fused features) — Close metrics ===")
    print(f"{'stock':13s} {'RMSE':>9s} {'MAE':>9s} {'MAPE%':>7s} {'R2':>7s}")
    for sym, per_target in res.items():
        m = per_target["Close"]
        print(f"{sym:13s} {m['RMSE']:9.2f} {m['MAE']:9.2f} {m['MAPE']:7.2f} {m['R2']:7.3f}")
