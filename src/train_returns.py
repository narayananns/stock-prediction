from __future__ import annotations

"""Returns-based modelling (rigour enhancement #2).

Predicting raw price levels inflates R² (the random walk already scores ~0.98),
so it can't show whether a model has real skill. Here the target is the next-day
SIMPLE RETURN of Close, r(t+1) = Close(t+1)/Close(t) - 1, which is (near-)stationary.
On returns the naive baseline is "predict 0 return", giving R²≈0, so any positive
return-R² or >50% directional accuracy is genuine skill. Price is reconstructed as
Close(t+1) = Close(t)·(1 + r_pred) for reporting.

Models are saved with a _ret suffix so the frozen price-mode artifacts are untouched.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .config import apply_seed, load_config
from .model_utils import train_and_save_model
from .train_lstm import build_lstm_model
from .train_gru import build_gru_model
from .train_transformer import build_transformer_model, PositionalEncoding
from .train_hybrid import build_hybrid_model
from .utils import ensure_directories, get_paths, load_dataframe, save_dataframe, save_json, setup_logging, slugify_symbol, train_val_split_time_series
from tensorflow.keras.models import load_model

logger = setup_logging(__name__)

BUILDERS = {
    "LSTM": build_lstm_model,
    "GRU": build_gru_model,
    "Transformer": build_transformer_model,
    "Hybrid": build_hybrid_model,
}


def build_return_sequences(df: pd.DataFrame, feats: list[str], lookback: int, train_ratio: float):
    working = df.copy().sort_values("Date").reset_index(drop=True)
    working = working.replace([np.inf, -np.inf], np.nan).ffill().bfill().dropna(subset=feats)
    train_frame, _ = train_val_split_time_series(working, split_ratio=train_ratio)
    split_index = len(train_frame)

    scaler = MinMaxScaler().fit(train_frame[feats])
    scaled = scaler.transform(working[feats]).astype(np.float32)
    close = working["Close"].to_numpy(dtype=np.float64)

    X, ret, base = [], [], []
    for i in range(lookback, len(working)):
        X.append(scaled[i - lookback : i])
        base.append(close[i - 1])              # today's close (window ends at i-1)
        ret.append(close[i] / close[i - 1] - 1.0)  # next-day return
    X = np.asarray(X, np.float32); ret = np.asarray(ret, np.float32); base = np.asarray(base, np.float64)

    n_train = split_index - lookback
    return {
        "x_train": X[:n_train], "x_test": X[n_train:],
        "r_train": ret[:n_train], "r_test": ret[n_train:],
        "base_test": base[n_train:],
    }


def _metrics(actual_close, pred_close, base, r_actual, r_pred):
    a, p = np.asarray(actual_close), np.asarray(pred_close)
    rmse = float(np.sqrt(np.mean((a - p) ** 2))); mae = float(np.mean(np.abs(a - p)))
    mape = float(np.mean(np.abs((a - p) / a)) * 100)
    r2_price = float(1 - np.sum((a - p) ** 2) / np.sum((a - np.mean(a)) ** 2))
    r2_ret = float(1 - np.sum((r_actual - r_pred) ** 2) / np.sum((r_actual - np.mean(r_actual)) ** 2))
    dir_acc = float(np.mean(np.sign(r_actual) == np.sign(r_pred)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2_price": r2_price, "R2_return": r2_ret, "DirAcc": dir_acc}


def train_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, dict[str, float]]:
    prefix = slugify_symbol(symbol)
    feats = config["indicators"]["feature_columns"]
    df = load_dataframe(paths.data_processed / f"{prefix}_featured.csv")
    data = build_return_sequences(df, feats, config["preprocessing"]["lookback"], config["preprocessing"]["train_ratio"])

    # Standardise the return target (fit on train) for stable optimisation.
    y_scaler = StandardScaler().fit(data["r_train"].reshape(-1, 1))
    y_train = y_scaler.transform(data["r_train"].reshape(-1, 1)).ravel()
    y_test = y_scaler.transform(data["r_test"].reshape(-1, 1)).ravel()
    r_actual = data["r_test"]
    actual_close = data["base_test"] * (1 + r_actual)

    results: dict[str, dict[str, float]] = {}
    for name, builder in BUILDERS.items():
        model = builder((data["x_train"].shape[1], data["x_train"].shape[2]), n_outputs=1)
        mname = f"{prefix}_{name.lower()}_ret_model"
        train_and_save_model(model, data["x_train"], y_train, data["x_test"], y_test,
                             model_name=mname, epochs=config["training"]["epochs"], batch_size=config["training"]["batch_size"])
        trained = load_model(paths.models / f"{mname}.keras", custom_objects={"PositionalEncoding": PositionalEncoding})
        r_pred = y_scaler.inverse_transform(np.asarray(trained.predict(data["x_test"], verbose=0)).reshape(-1, 1)).ravel()
        pred_close = data["base_test"] * (1 + r_pred)
        results[name] = _metrics(actual_close, pred_close, data["base_test"], r_actual, r_pred)
        logger.info("[%s] %s(returns) -> R2_return %.4f DirAcc %.1f%%", symbol, name, results[name]["R2_return"], results[name]["DirAcc"])
    return results


def train_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    apply_seed(config)
    paths = ensure_directories(get_paths())
    all_results = {sym: train_symbol(sym, config, paths) for sym in config["data"]["stocks"]}

    rows = [{"Stock": s, "Model": m, **{k: round(v, 4) for k, v in met.items()}}
            for s, models in all_results.items() for m, met in models.items()]
    df = pd.DataFrame(rows)
    save_dataframe(df, paths.tables / "returns_results.csv")
    save_json(all_results, paths.results / "returns_results.json")
    return all_results


if __name__ == "__main__":
    res = train_all()
    print("\n=== Returns-mode results (honest skill: R2_return>0 and DirAcc>50 = signal) ===")
    print(f"{'Stock':13s} {'Model':12s} {'R2_return':>10s} {'DirAcc%':>8s} {'price_RMSE':>10s}")
    for s, models in res.items():
        for m, met in models.items():
            print(f"{s:13s} {m:12s} {met['R2_return']:10.4f} {met['DirAcc']:8.1f} {met['RMSE']:10.2f}")
