from __future__ import annotations

"""Phase 15 — ablation study (spec §19).

Answers "does financial-news sentiment improve next-day forecasting?" by comparing
four configurations on identical splits/targets/metrics:

  A. LSTM + market data only (OHLCV, 5 features)      -> trained here
  B. LSTM + technical indicators (15 features)        -> reused from baseline run
  C. Hybrid LSTM-Transformer (15 features)            -> reused from baseline run
  D. Hybrid + FinBERT (19 fused features)             -> reused from Phase 13

Only arms A and D are trained here; B and C are read from the already-computed
baseline evaluation reports so the comparison stays consistent and cheap. All
metrics are the real Close-target test-set metrics in rupee units.
"""

from typing import Any

import pandas as pd

from .config import apply_seed, load_config
from .evaluation import evaluate_multioutput
from .fusion import SENTIMENT_COLUMNS
from .model_utils import train_and_save_model
from .preprocessing import prepare_dataset
from .train_lstm import build_lstm_model
from .train_hybrid_finbert import MODEL_TAG as HF_TAG
from .inference import load_forecasting_model
from .utils import ensure_directories, get_paths, load_dataframe, load_json, save_dataframe, save_json, setup_logging, slugify_symbol
from tensorflow.keras.models import load_model
from .train_transformer import PositionalEncoding

logger = setup_logging(__name__)

MARKET_ONLY = ["Open", "High", "Low", "Close", "Volume"]


def _train_lstm_market_only(symbol: str, config: dict[str, Any], paths) -> dict[str, dict[str, float]]:
    prefix = slugify_symbol(symbol)
    featured = load_dataframe(paths.data_processed / f"{prefix}_featured.csv")
    artifacts = prepare_dataset(
        featured,
        feature_columns=MARKET_ONLY,
        lookback=config["preprocessing"]["lookback"],
        train_ratio=config["preprocessing"]["train_ratio"],
        symbol=symbol,
        scaler_name="ablA_market_scaler.joblib",
        target_columns=config["preprocessing"].get("target_columns"),
    )
    model = build_lstm_model((artifacts.x_train.shape[1], artifacts.x_train.shape[2]), n_outputs=len(artifacts.target_columns))
    name = f"{prefix}_ablA_lstm_market_model"
    train_and_save_model(model, artifacts.x_train, artifacts.y_train, artifacts.x_test, artifacts.y_test,
                         model_name=name, epochs=config["training"]["epochs"], batch_size=config["training"]["batch_size"])
    trained = load_model(paths.models / f"{name}.keras", custom_objects={"PositionalEncoding": PositionalEncoding})
    return evaluate_multioutput(trained, artifacts)


def run_ablation(config: dict[str, Any] | None = None) -> pd.DataFrame:
    config = config or load_config()
    apply_seed(config)
    paths = ensure_directories(get_paths())

    rows = []
    for symbol in config["data"]["stocks"]:
        prefix = slugify_symbol(symbol)
        # Arms B and C reused from baseline evaluation report {model: {target: metrics}}.
        baseline = load_json(paths.results / f"{prefix}_evaluation_report.json")
        arm_b = baseline["LSTM"]["Close"]
        arm_c = baseline["Hybrid"]["Close"]
        # Arm D reused from Phase 13 hybrid+finbert report.
        hf = load_json(paths.results / f"{prefix}_hybrid_finbert_evaluation_report.json")
        arm_d = hf[HF_TAG]["Close"]
        # Arm A trained here.
        logger.info("[%s] training ablation arm A (LSTM market-only)", symbol)
        arm_a = _train_lstm_market_only(symbol, config, paths)["Close"]

        for arm, label, met in [
            ("A", "LSTM + market", arm_a),
            ("B", "LSTM + indicators", arm_b),
            ("C", "Hybrid", arm_c),
            ("D", "Hybrid + FinBERT", arm_d),
        ]:
            rows.append({"Stock": symbol, "Arm": arm, "Config": label,
                         "RMSE": round(met["RMSE"], 2), "MAE": round(met["MAE"], 2),
                         "MAPE": round(met["MAPE"], 2), "R2": round(met["R2"], 4)})

    df = pd.DataFrame(rows)
    save_dataframe(df, paths.tables / "ablation_study.csv")

    # Average per arm across stocks.
    avg = df.groupby(["Arm", "Config"])[["RMSE", "MAE", "MAPE", "R2"]].mean().round(3).reset_index()
    save_dataframe(avg, paths.tables / "ablation_study_average.csv")
    save_json({"per_stock": rows, "average": avg.to_dict(orient="records")}, paths.results / "ablation_summary.json")
    return df


if __name__ == "__main__":
    df = run_ablation()
    avg = df.groupby(["Arm", "Config"])[["RMSE", "MAE", "MAPE", "R2"]].mean().round(3)
    print("\n=== Ablation study — average across 5 stocks (Close target) ===")
    print(avg.to_string())
