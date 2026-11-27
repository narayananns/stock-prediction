from __future__ import annotations

"""Phase 16 — consolidated result tables (spec §20, §21, §36).

Builds, from the real per-stock evaluation reports:
  - baseline_multistock_full.csv : every model × stock × OHLC target
  - table3_baseline_close.csv    : Table III — baseline comparison (Close, avg + per stock)
  - table5_per_stock_close.csv   : Table V — per-stock Close metrics, best model marked
Reads only saved artifacts; never recomputes or fabricates.
"""

from typing import Any

import pandas as pd

from .config import load_config
from .utils import ensure_directories, get_paths, load_json, save_dataframe, setup_logging, slugify_symbol

logger = setup_logging(__name__)
BASE_MODELS = ["LSTM", "GRU", "Transformer", "Hybrid"]
METRICS = ["RMSE", "MAE", "MAPE", "R2"]


def _load_reports(config: dict[str, Any], paths):
    reports = {}
    for symbol in config["data"]["stocks"]:
        prefix = slugify_symbol(symbol)
        base = paths.results / f"{prefix}_evaluation_report.json"
        hf = paths.results / f"{prefix}_hybrid_finbert_evaluation_report.json"
        entry = load_json(base) if base.exists() else {}
        if hf.exists():
            entry["Hybrid + FinBERT"] = {"": None, **load_json(hf).get("hybrid_finbert", {})}
            entry["Hybrid + FinBERT"].pop("", None)
        reports[symbol] = entry
    return reports


def build_tables(config: dict[str, Any] | None = None) -> dict[str, pd.DataFrame]:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    reports = _load_reports(config, paths)
    targets = config["preprocessing"]["target_columns"]
    models = BASE_MODELS + ["Hybrid + FinBERT"]

    # Full per-target table.
    full_rows = []
    for symbol, entry in reports.items():
        for model in models:
            if model not in entry:
                continue
            for target in targets:
                if target in entry[model]:
                    m = entry[model][target]
                    full_rows.append({"Stock": symbol, "Model": model, "Target": target,
                                      **{k: round(m[k], 4) for k in METRICS}})
    full = pd.DataFrame(full_rows)
    save_dataframe(full, paths.tables / "baseline_multistock_full.csv")

    # Table III — baseline comparison on Close (per stock + AVG).
    close = full[full["Target"] == "Close"]
    t3 = close.pivot_table(index="Model", columns="Stock", values="RMSE")
    t3["AVG_RMSE"] = close.groupby("Model")["RMSE"].mean().round(2)
    t3["AVG_R2"] = close.groupby("Model")["R2"].mean().round(3)
    t3 = t3.reindex([m for m in models if m in t3.index])
    save_dataframe(t3.reset_index(), paths.tables / "table3_baseline_close.csv")

    # Table V — per-stock Close, best model (lowest RMSE) flagged.
    t5_rows = []
    for symbol in reports:
        sub = close[close["Stock"] == symbol]
        if sub.empty:
            continue
        best = sub.loc[sub["RMSE"].idxmin(), "Model"]
        for _, r in sub.iterrows():
            t5_rows.append({"Stock": symbol, "Model": r["Model"], "RMSE": r["RMSE"],
                            "MAE": r["MAE"], "MAPE": r["MAPE"], "R2": r["R2"],
                            "Best": "★" if r["Model"] == best else ""})
    t5 = pd.DataFrame(t5_rows)
    save_dataframe(t5, paths.tables / "table5_per_stock_close.csv")

    logger.info("Wrote tables: full(%s rows), Table III, Table V", len(full))
    return {"full": full, "table3": t3, "table5": t5}


if __name__ == "__main__":
    tabs = build_tables()
    print("\n=== Table III — Baseline comparison (Close RMSE per stock + averages) ===")
    print(tabs["table3"].to_string())
