from __future__ import annotations

"""Volatility prediction (Tier-2 enhancement) — what the framework CAN predict.

Next-day *direction* is ~unpredictable (efficient markets), but volatility
CLUSTERS (calm follows calm, turbulence follows turbulence), so realized
volatility is genuinely forecastable. Target: next-day absolute return
(a standard realized-vol proxy). A positive R² here shows the pipeline extracts
real structure — the honest counterpoint to the near-chance direction result.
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


def _make_vol_tabular(df: pd.DataFrame, base_feats: list[str]):
    d = df.copy()
    d["ret"] = d["Close"].pct_change()
    d["abs_ret"] = d["ret"].abs()
    for lag in range(1, 6):
        d[f"absret_lag{lag}"] = d["abs_ret"].shift(lag)
    d["vol_5"] = d["ret"].rolling(5).std()
    d["vol_10"] = d["ret"].rolling(10).std()
    d["vol_20"] = d["ret"].rolling(20).std()
    # Target: realized volatility over the NEXT 5 trading days (much less noisy than
    # a single-day proxy; volatility clustering makes this genuinely forecastable).
    d["target_fwd_vol5"] = d["ret"].rolling(5).std().shift(-5)
    feats = base_feats + [f"absret_lag{l}" for l in range(1, 6)] + ["vol_5", "vol_10", "vol_20"]
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=feats + ["target_fwd_vol5"])
    return d[feats], d["target_fwd_vol5"], feats


def train_symbol(symbol: str, config: dict[str, Any], paths) -> dict[str, Any]:
    prefix = slugify_symbol(symbol)
    base_feats = list(config["indicators"]["feature_columns"]) + CONTEXT_COLUMNS + EVENT_COLUMNS
    df = load_dataframe(paths.data_processed / f"{prefix}_enriched.csv")
    X, y, feats = _make_vol_tabular(df, base_feats)
    split = int(len(X) * config["preprocessing"]["train_ratio"])
    Xtr, Xte, ytr, yte = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]

    model = XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, random_state=config["reproducibility"]["seed"], n_jobs=2)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    r2 = float(1 - np.sum((yte - pred) ** 2) / np.sum((yte - yte.mean()) ** 2))
    corr = float(np.corrcoef(yte, pred)[0, 1])
    top = sorted(zip(feats, model.feature_importances_), key=lambda t: -t[1])[:5]
    logger.info("[%s] volatility -> R2 %.3f corr %.3f", symbol, r2, corr)
    return {"R2": round(r2, 4), "corr": round(corr, 4),
            "top_features": [{"feature": f, "importance": round(float(i), 4)} for f, i in top]}


def train_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    results = {sym: train_symbol(sym, config, paths) for sym in config["data"]["stocks"]}
    rows = [{"Stock": s, "Target": "next-day realized volatility", "R2": r["R2"], "Corr": r["corr"]} for s, r in results.items()]
    save_dataframe(pd.DataFrame(rows), paths.tables / "volatility_results.csv")
    save_json(results, paths.results / "volatility_results.json")
    return results


if __name__ == "__main__":
    res = train_all()
    print("\n=== Volatility prediction (positive R2 = real, predictable structure) ===")
    for s, r in res.items():
        top = ", ".join(t["feature"] for t in r["top_features"][:3])
        print(f"{s:13s} R2 {r['R2']:+.3f}  corr {r['corr']:+.3f}   top: {top}")
