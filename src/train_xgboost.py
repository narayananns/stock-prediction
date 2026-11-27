from __future__ import annotations

"""Gradient-boosted trees baseline (Tier-2 enhancement) + feature importance.

On tabular financial features, gradient boosting is often as strong as or stronger
than deep nets and trains in seconds. Target is the next-day Close return (honest,
stationary). Uses the enriched features (indicators + market context) plus explicit
lagged-return and realized-volatility features, and reports directional accuracy,
return-R², and the top predictive features (explainability the deep models lack).
"""

from typing import Any

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .config import load_config
from .market_context import CONTEXT_COLUMNS
from .corporate_events import EVENT_COLUMNS
from .utils import ensure_directories, get_paths, load_dataframe, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)


def _make_tabular(df: pd.DataFrame, base_feats: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    d = df.copy()
    d["ret"] = d["Close"].pct_change()
    for lag in range(1, 6):
        d[f"ret_lag{lag}"] = d["ret"].shift(lag)
    d["vol_5"] = d["ret"].rolling(5).std()
    d["vol_10"] = d["ret"].rolling(10).std()
    d["vol_chg"] = d["Volume"].pct_change()
    d["target_next_ret"] = d["ret"].shift(-1)  # predict next-day return
    feats = base_feats + [f"ret_lag{l}" for l in range(1, 6)] + ["vol_5", "vol_10", "vol_chg"]
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=feats + ["target_next_ret"])
    return d[feats], d["target_next_ret"], feats


def train_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, Any]:
    prefix = slugify_symbol(symbol)
    base_feats = list(config["indicators"]["feature_columns"]) + CONTEXT_COLUMNS + EVENT_COLUMNS
    df = load_dataframe(paths.data_processed / f"{prefix}_enriched.csv")
    X, y, feats = _make_tabular(df, base_feats)

    split = int(len(X) * config["preprocessing"]["train_ratio"])
    Xtr, Xte, ytr, yte = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]
    model = XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, random_state=config["reproducibility"]["seed"], n_jobs=2)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    r2 = float(1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2))
    dir_acc = float(np.mean(np.sign(yte.to_numpy()) == np.sign(pred)) * 100)
    importinstances = sorted(zip(feats, model.feature_importances_), key=lambda t: -t[1])[:6]
    logger.info("[%s] XGBoost -> R2_return %.4f DirAcc %.1f%%", symbol, r2, dir_acc)
    return {"R2_return": round(r2, 4), "DirAcc": round(dir_acc, 2),
            "top_features": [{"feature": f, "importance": round(float(i), 4)} for f, i in importinstances]}


def train_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    results = {sym: train_symbol(sym, config, paths) for sym in config["data"]["stocks"]}
    rows = [{"Stock": s, "Model": "XGBoost", "R2_return": r["R2_return"], "DirAcc": r["DirAcc"]} for s, r in results.items()]
    save_dataframe(pd.DataFrame(rows), paths.tables / "xgboost_results.csv")
    save_json(results, paths.results / "xgboost_results.json")
    return results


if __name__ == "__main__":
    res = train_all()
    print("\n=== XGBoost (returns, enriched features) ===")
    for s, r in res.items():
        top = ", ".join(f"{t['feature']}({t['importance']})" for t in r["top_features"][:3])
        print(f"{s:13s} R2_ret {r['R2_return']:+.4f}  DirAcc {r['DirAcc']:5.1f}%   top: {top}")
