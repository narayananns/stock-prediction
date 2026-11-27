from __future__ import annotations

"""Naive persistence baseline + directional accuracy (rigour enhancement).

In next-day price forecasting the honest benchmark is the random walk:
predict Close(t+1) = Close(t). Because daily prices are highly autocorrelated,
R² on price levels is inflated (~0.98) for *any* method, so a model is only
useful if it BEATS persistence. We also report directional accuracy — did the
model get the up/down direction right — which is what actually matters and is
near-chance (~50%) here. Computed from saved models on the frozen test set.
"""

from typing import Any

import numpy as np
import pandas as pd

from .config import load_config
from .inference import load_forecasting_model
from .preprocessing import prepare_dataset
from .utils import ensure_directories, get_paths, inverse_transform_column, load_dataframe, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)
MODELS = ["LSTM", "GRU", "Transformer", "Hybrid"]


def _metrics(actual: np.ndarray, pred: np.ndarray, today: np.ndarray) -> dict[str, float]:
    actual, pred = np.asarray(actual), np.asarray(pred)
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mae = float(np.mean(np.abs(actual - pred)))
    mape = float(np.mean(np.abs((actual - pred) / np.clip(actual, 1e-8, None))) * 100)
    r2 = float(1 - np.sum((actual - pred) ** 2) / np.sum((actual - np.mean(actual)) ** 2))
    dir_acc = float(np.mean(np.sign(actual - today) == np.sign(pred - today)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2, "DirAcc": dir_acc}


def run(config: dict[str, Any] | None = None) -> pd.DataFrame:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    feats = config["indicators"]["feature_columns"]
    targets = config["preprocessing"]["target_columns"]
    ci, tci, n = feats.index("Close"), targets.index("Close"), len(feats)

    rows = []
    for symbol in config["data"]["stocks"]:
        prefix = slugify_symbol(symbol)
        df = load_dataframe(paths.data_processed / f"{prefix}_featured.csv")
        art = prepare_dataset(df, feature_columns=feats, lookback=config["preprocessing"]["lookback"],
                              train_ratio=config["preprocessing"]["train_ratio"], symbol=symbol, target_columns=targets)
        today = inverse_transform_column(art.scaler, art.x_test[:, -1, ci], ci, n)
        actual = inverse_transform_column(art.scaler, art.y_test[:, tci], ci, n)

        naive = _metrics(actual, today, today)  # persistence: pred = today's close
        rows.append({"Stock": symbol, "Model": "Naive (random walk)", **{k: round(v, 3) for k, v in naive.items()}, "Beats_naive": "—"})
        for model in MODELS:
            m = load_forecasting_model(prefix, model)
            pred = inverse_transform_column(art.scaler, np.asarray(m.predict(art.x_test, verbose=0))[:, tci], ci, n)
            met = _metrics(actual, pred, today)
            rows.append({"Stock": symbol, "Model": model, **{k: round(v, 3) for k, v in met.items()},
                         "Beats_naive": "yes" if met["RMSE"] < naive["RMSE"] else "no"})
        logger.info("%s naive RMSE %.2f (R2 %.3f)", symbol, naive["RMSE"], naive["R2"])

    df = pd.DataFrame(rows)
    save_dataframe(df, paths.tables / "naive_comparison.csv")
    # Honest headline: how often does any model beat naive, and mean directional accuracy?
    model_rows = df[df["Model"] != "Naive (random walk)"]
    summary = {
        "models_beating_naive_rmse": int((model_rows["Beats_naive"] == "yes").sum()),
        "total_model_stock_pairs": int(len(model_rows)),
        "mean_directional_accuracy_pct": round(float(model_rows["DirAcc"].mean()), 2),
        "interpretation": "On price levels no model reliably beats the random walk; directional accuracy is near 50% (chance).",
    }
    save_json(summary, paths.results / "naive_baseline_summary.json")
    return df


if __name__ == "__main__":
    df = run()
    print("\n=== Naive random-walk baseline vs models (frozen test set) ===")
    print(df.to_string(index=False))
    s = load_config()
    import json
    print("\n" + json.dumps(json.load(open(get_paths().results / "naive_baseline_summary.json")), indent=2))
