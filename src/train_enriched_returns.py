from __future__ import annotations

"""Returns modelling WITH market-context features (enhancement capstone).

Same honest returns setup as src.train_returns, but the input feature set is
extended with the market/macro context columns (NIFTY, India VIX, USD/INR, crude,
S&P500 overnight lead). Tests whether systematic + macro context lifts directional
accuracy above the ~51-53% seen with OHLCV+indicators alone. Reports side by side.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import apply_seed, load_config
from .market_context import CONTEXT_COLUMNS
from .corporate_events import EVENT_COLUMNS
from .model_utils import train_and_save_model
from .train_returns import BUILDERS, build_return_sequences, _metrics

EXTRA_COLUMNS = CONTEXT_COLUMNS + EVENT_COLUMNS
from .train_transformer import PositionalEncoding
from .utils import ensure_directories, get_paths, load_dataframe, save_dataframe, save_json, setup_logging, slugify_symbol
from tensorflow.keras.models import load_model


logger = setup_logging(__name__)


def train_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, dict[str, float]]:
    prefix = slugify_symbol(symbol)
    feats = list(config["indicators"]["feature_columns"]) + EXTRA_COLUMNS
    df = load_dataframe(paths.data_processed / f"{prefix}_enriched.csv")
    data = build_return_sequences(df, feats, config["preprocessing"]["lookback"], config["preprocessing"]["train_ratio"])

    y_scaler = StandardScaler().fit(data["r_train"].reshape(-1, 1))
    y_train = y_scaler.transform(data["r_train"].reshape(-1, 1)).ravel()
    y_test = y_scaler.transform(data["r_test"].reshape(-1, 1)).ravel()
    r_actual = data["r_test"]; actual_close = data["base_test"] * (1 + r_actual)

    results: dict[str, dict[str, float]] = {}
    for name, builder in BUILDERS.items():
        model = builder((data["x_train"].shape[1], data["x_train"].shape[2]), n_outputs=1)
        mname = f"{prefix}_{name.lower()}_ret_ctx_model"
        train_and_save_model(model, data["x_train"], y_train, data["x_test"], y_test,
                             model_name=mname, epochs=config["training"]["epochs"], batch_size=config["training"]["batch_size"])
        trained = load_model(paths.models / f"{mname}.keras", custom_objects={"PositionalEncoding": PositionalEncoding})
        r_pred = y_scaler.inverse_transform(np.asarray(trained.predict(data["x_test"], verbose=0)).reshape(-1, 1)).ravel()
        pred_close = data["base_test"] * (1 + r_pred)
        results[name] = _metrics(actual_close, pred_close, data["base_test"], r_actual, r_pred)
        logger.info("[%s] %s(returns+ctx) -> R2_return %.4f DirAcc %.1f%%", symbol, name, results[name]["R2_return"], results[name]["DirAcc"])
    return results


def train_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    apply_seed(config)
    paths = ensure_directories(get_paths())
    all_results = {sym: train_symbol(sym, config, paths) for sym in config["data"]["stocks"]}
    rows = [{"Stock": s, "Model": m, **{k: round(v, 4) for k, v in met.items()}}
            for s, models in all_results.items() for m, met in models.items()]
    save_dataframe(pd.DataFrame(rows), paths.tables / "returns_enriched_results.csv")
    save_json(all_results, paths.results / "returns_enriched_results.json")
    return all_results


if __name__ == "__main__":
    res = train_all()
    print("\n=== Returns + market-context — directional accuracy (vs plain returns) ===")
    for s, models in res.items():
        for m, met in models.items():
            print(f"{s:13s} {m:12s} R2_ret {met['R2_return']:8.4f}  DirAcc {met['DirAcc']:5.1f}%")
