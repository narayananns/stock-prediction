from __future__ import annotations

"""Ensemble of the full-feature returns models (accuracy/robustness enhancement).

Averaging diverse models cancels idiosyncratic errors and usually gives steadier
directional accuracy than any single model. This loads the four full-feature
(returns + all context/event) models per stock, averages their predicted returns,
and reports ensemble directional accuracy vs the best individual model. Runs after
src.train_enriched_returns has produced the *_ret_ctx_model files.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model

from .config import apply_seed, load_config
from .train_enriched_returns import EXTRA_COLUMNS
from .train_returns import BUILDERS, build_return_sequences
from .train_transformer import PositionalEncoding
from .utils import ensure_directories, get_paths, load_dataframe, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)


def run(config: dict[str, Any] | None = None) -> pd.DataFrame:
    config = config or load_config()
    apply_seed(config)
    paths = ensure_directories(get_paths())
    feats = list(config["indicators"]["feature_columns"]) + EXTRA_COLUMNS

    rows = []
    for symbol in config["data"]["stocks"]:
        prefix = slugify_symbol(symbol)
        data = build_return_sequences(load_dataframe(paths.data_processed / f"{prefix}_enriched.csv"),
                                      feats, config["preprocessing"]["lookback"], config["preprocessing"]["train_ratio"])
        y_scaler = StandardScaler().fit(data["r_train"].reshape(-1, 1))
        r_actual = data["r_test"]

        preds = {}
        for name in BUILDERS:
            path = paths.models / f"{prefix}_{name.lower()}_ret_ctx_model.keras"
            if not path.exists():
                continue
            model = load_model(path, custom_objects={"PositionalEncoding": PositionalEncoding})
            scaled = np.asarray(model.predict(data["x_test"], verbose=0)).reshape(-1, 1)
            preds[name] = y_scaler.inverse_transform(scaled).ravel()
        if not preds:
            continue
        ens = np.mean(list(preds.values()), axis=0)
        def diracc(p): return float(np.mean(np.sign(r_actual) == np.sign(p)) * 100)
        best_ind = max(preds, key=lambda k: diracc(preds[k]))
        rows.append({"Stock": symbol, "Ensemble_DirAcc": round(diracc(ens), 2),
                     "Best_individual": best_ind, "Best_ind_DirAcc": round(diracc(preds[best_ind]), 2),
                     "n_models": len(preds)})
        logger.info("%s ensemble DirAcc %.1f%% (best individual %s %.1f%%)", symbol, diracc(ens), best_ind, diracc(preds[best_ind]))

    df = pd.DataFrame(rows)
    save_dataframe(df, get_paths().tables / "ensemble_results.csv")
    save_json({"mean_ensemble_diracc": round(float(df["Ensemble_DirAcc"].mean()), 2),
               "mean_best_individual_diracc": round(float(df["Best_ind_DirAcc"].mean()), 2)},
              get_paths().results / "ensemble_summary.json")
    return df


if __name__ == "__main__":
    df = run()
    print("\n=== Ensemble (avg of 4 full-feature returns models) vs best individual ===")
    print(df.to_string(index=False))
