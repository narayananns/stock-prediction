from __future__ import annotations

"""Export test-set predictions of the saved returns-mode models (no retraining).

The price-level models collapse to a flat line on the test period because the
test prices sit above the training range (MinMax scaling cannot extrapolate).
The returns-mode models (src/train_returns.py) predict the next-day return, so
they are range-free; price is reconstructed as Close(t+1) = Close(t)·(1 + r_pred).

This module reloads the saved *_ret_model.keras files, rebuilds the exact same
test windows, and writes per-stock prediction CSVs for the dashboard. It also
re-computes the metrics and checks them against results/tables/returns_results.csv
so every number shown in the dashboard is traceable to a real training run.

Also saves the train-fit feature scaler and return scaler per stock, so the
dashboard can make a live next-day forecast with the same preprocessing.

Run:  python -m src.returns_predictions
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model

from .config import load_config
from .train_returns import BUILDERS, _metrics, build_return_sequences
from .train_transformer import PositionalEncoding
from .utils import ensure_directories, get_paths, load_dataframe, save_dataframe, save_json, setup_logging, slugify_symbol, train_val_split_time_series

import joblib
from sklearn.preprocessing import MinMaxScaler

logger = setup_logging(__name__)


def export_symbol(symbol: str, config: dict, paths) -> dict[str, dict[str, float]]:
    prefix = slugify_symbol(symbol)
    feats = config["indicators"]["feature_columns"]
    lookback = config["preprocessing"]["lookback"]
    ratio = config["preprocessing"]["train_ratio"]
    df = load_dataframe(paths.data_processed / f"{prefix}_featured.csv")
    data = build_return_sequences(df, feats, lookback, ratio)

    # Same preprocessing as build_return_sequences, to recover dates and the scaler.
    working = df.copy().sort_values("Date").reset_index(drop=True)
    working = working.replace([np.inf, -np.inf], np.nan).ffill().bfill().dropna(subset=feats)
    train_frame, _ = train_val_split_time_series(working, split_ratio=ratio)
    x_scaler = MinMaxScaler().fit(train_frame[feats])
    n_train = len(train_frame) - lookback
    dates = pd.to_datetime(working["Date"]).iloc[lookback:].reset_index(drop=True).iloc[n_train:].reset_index(drop=True)

    y_scaler = StandardScaler().fit(data["r_train"].reshape(-1, 1))
    joblib.dump({"x_scaler": x_scaler, "y_scaler": y_scaler, "features": feats},
                paths.models / f"{prefix}_ret_scalers.joblib")

    r_actual = data["r_test"].astype(np.float64)
    base = data["base_test"]
    actual_close = base * (1 + r_actual)
    out = pd.DataFrame({"Date": dates, "Prev_Close": base, "Actual_Close": actual_close, "Actual_Return": r_actual})
    # Random-walk baseline: tomorrow = today.
    out["Naive_Close"] = base

    results: dict[str, dict[str, float]] = {}
    for name in BUILDERS:
        mpath = paths.models / f"{prefix}_{name.lower()}_ret_model.keras"
        if not mpath.exists():
            logger.warning("Missing %s", mpath)
            continue
        model = load_model(mpath, custom_objects={"PositionalEncoding": PositionalEncoding})
        r_pred = y_scaler.inverse_transform(np.asarray(model.predict(data["x_test"], verbose=0)).reshape(-1, 1)).ravel()
        out[f"{name}_Close"] = base * (1 + r_pred)
        out[f"{name}_Return"] = r_pred
        results[name] = _metrics(actual_close, base * (1 + r_pred), base, r_actual, r_pred)

    save_dataframe(out, paths.data_processed / f"{prefix}_returns_test_predictions.csv")
    return results


def verify(results: dict, paths) -> pd.DataFrame:
    """Compare re-computed metrics with the saved returns_results.csv table."""
    saved = pd.read_csv(paths.tables / "returns_results.csv")
    rows = []
    for symbol, models in results.items():
        for name, met in models.items():
            ref = saved[(saved["Stock"] == symbol) & (saved["Model"] == name)]
            if ref.empty:
                continue
            ref = ref.iloc[0]
            rows.append({"Stock": symbol, "Model": name,
                         "DirAcc_saved": ref["DirAcc"], "DirAcc_now": round(met["DirAcc"], 4),
                         "RMSE_saved": ref["RMSE"], "RMSE_now": round(met["RMSE"], 4)})
    return pd.DataFrame(rows)


def main() -> None:
    config = load_config()
    paths = ensure_directories(get_paths())
    results = {sym: export_symbol(sym, config, paths) for sym in config["data"]["stocks"]}
    save_json(results, paths.results / "returns_test_predictions_metrics.json")
    check = verify(results, paths)
    print(check.to_string(index=False))
    max_diff = (check["DirAcc_saved"] - check["DirAcc_now"]).abs().max()
    print(f"\nMax directional-accuracy difference vs saved table: {max_diff:.4f} percentage points")


if __name__ == "__main__":
    main()
