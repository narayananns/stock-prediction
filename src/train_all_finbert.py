from __future__ import annotations

"""News-enhanced variants of ALL models — completes the 2x4 ablation.

Trains LSTM, GRU, Transformer and Hybrid on the FUSED feature matrix
(15 market/indicator + 4 FinBERT sentiment features), so each architecture has a
"with news" counterpart to its market-only baseline (from src.train_all). Same
next-day OHLC target, same protocol — the only difference is the 4 sentiment
columns — so the comparison isolates the contribution of financial-news sentiment.
Models are saved as <prefix>_<model>_finbert_model.keras.
"""

from typing import Any

from .config import apply_seed, load_config
from .evaluation import evaluate_multioutput, save_evaluation_report
from .fusion import SENTIMENT_COLUMNS
from .model_utils import save_model_summary, train_and_save_model
from .preprocessing import prepare_dataset
from .train_lstm import build_lstm_model
from .train_gru import build_gru_model
from .train_transformer import build_transformer_model, PositionalEncoding
from .train_hybrid import build_hybrid_model
from tensorflow.keras.models import load_model
from .utils import ensure_directories, get_paths, load_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)

BUILDERS = {
    "LSTM": build_lstm_model,
    "GRU": build_gru_model,
    "Transformer": build_transformer_model,
    "Hybrid": build_hybrid_model,
}


def train_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, dict[str, dict[str, float]]]:
    prefix = slugify_symbol(symbol)
    fused = load_dataframe(paths.data_processed / f"{prefix}_fused.csv")
    feats = list(config["indicators"]["feature_columns"]) + SENTIMENT_COLUMNS
    artifacts = prepare_dataset(
        fused, feature_columns=feats, lookback=config["preprocessing"]["lookback"],
        train_ratio=config["preprocessing"]["train_ratio"], symbol=symbol,
        scaler_name="fused_scaler.joblib", target_columns=config["preprocessing"].get("target_columns"),
    )
    n_out = len(artifacts.target_columns)
    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, builder in BUILDERS.items():
        model = builder((artifacts.x_train.shape[1], artifacts.x_train.shape[2]), n_outputs=n_out)
        mname = f"{prefix}_{name.lower()}_finbert_model"
        save_model_summary(model, f"{prefix}_{name.lower()}_finbert_model_summary.txt")
        train_and_save_model(model, artifacts.x_train, artifacts.y_train, artifacts.x_test, artifacts.y_test,
                             model_name=mname, epochs=config["training"]["epochs"], batch_size=config["training"]["batch_size"])
        trained = load_model(paths.models / f"{mname}.keras", custom_objects={"PositionalEncoding": PositionalEncoding})
        results[name] = evaluate_multioutput(trained, artifacts, plot_prefix=f"{name}_finbert")
        logger.info("[%s] %s+FinBERT -> Close R2 %.3f", symbol, name, results[name]["Close"]["R2"])
    save_evaluation_report(results, prefix=f"{prefix}_all_finbert")
    return results


def train_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    apply_seed(config)
    paths = ensure_directories(get_paths())
    all_results = {sym: train_symbol(sym, config, paths) for sym in config["data"]["stocks"]}
    save_json(all_results, paths.results / "all_finbert_results.json")
    return all_results


if __name__ == "__main__":
    res = train_all()
    print("\n=== News-enhanced models trained (Close R2 per stock) ===")
    for sym, models in res.items():
        cells = " ".join(f"{m}:{v['Close']['R2']:+.2f}" for m, v in models.items())
        print(f"{sym:13s} {cells}")
