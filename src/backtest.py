from __future__ import annotations

"""Trading backtest with transaction costs (economic-value enhancement).

Directional accuracy only matters if it survives costs. This simulates a simple
long/flat strategy on the test set: go long the next day when the model predicts
an up move, else hold cash. Net returns include a round-trip transaction cost on
every position change, and are compared against buy-and-hold. Reports total
return, annualised Sharpe, max drawdown, #trades — the honest test of usefulness.
"""

from typing import Any

import numpy as np
import pandas as pd

from .config import load_config
from .inference import load_forecasting_model
from .preprocessing import prepare_dataset
from .utils import ensure_directories, get_paths, inverse_transform_column, load_dataframe, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)
COST = 0.001  # 0.1% per position change (round-trip approximation)


def _stats(net_rets: np.ndarray) -> dict[str, float]:
    cum = float(np.prod(1 + net_rets) - 1)
    sharpe = float(np.mean(net_rets) / (np.std(net_rets) + 1e-9) * np.sqrt(252))
    equity = np.cumprod(1 + net_rets)
    dd = float(((equity - np.maximum.accumulate(equity)) / np.maximum.accumulate(equity)).min())
    return {"total_return_pct": round(cum * 100, 2), "sharpe": round(sharpe, 2), "max_drawdown_pct": round(dd * 100, 2)}


def backtest_symbol(symbol: str, config: dict[str, Any], paths, model_name: str = "GRU") -> dict[str, Any]:
    prefix = slugify_symbol(symbol)
    feats = config["indicators"]["feature_columns"]; targets = config["preprocessing"]["target_columns"]
    ci, tci, n = feats.index("Close"), targets.index("Close"), len(feats)
    df = load_dataframe(paths.data_processed / f"{prefix}_featured.csv")
    art = prepare_dataset(df, feature_columns=feats, lookback=config["preprocessing"]["lookback"],
                          train_ratio=config["preprocessing"]["train_ratio"], symbol=symbol, target_columns=targets)
    today = inverse_transform_column(art.scaler, art.x_test[:, -1, ci], ci, n)
    actual = inverse_transform_column(art.scaler, art.y_test[:, tci], ci, n)
    actual_ret = actual / today - 1

    model = load_forecasting_model(prefix, model_name)
    pred = inverse_transform_column(art.scaler, np.asarray(model.predict(art.x_test, verbose=0))[:, tci], ci, n)
    signal = (pred > today).astype(float)  # 1 = long next day, 0 = flat

    turnover = np.abs(np.diff(np.concatenate([[0], signal])))
    strat_net = signal * actual_ret - COST * turnover
    bh = _stats(actual_ret)                # buy-and-hold
    strat = _stats(strat_net)              # model long/flat
    return {
        "model": model_name,
        "strategy": strat,
        "buy_and_hold": bh,
        "n_trades": int(turnover.sum()),
        "days": int(len(actual_ret)),
        "beats_bh": strat["total_return_pct"] > bh["total_return_pct"],
    }


def run(config: dict[str, Any] | None = None, model_name: str = "GRU") -> pd.DataFrame:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    rows = []
    for symbol in config["data"]["stocks"]:
        r = backtest_symbol(symbol, config, paths, model_name)
        rows.append({"Stock": symbol, "Model": r["model"],
                     "Strat_return%": r["strategy"]["total_return_pct"], "Strat_Sharpe": r["strategy"]["sharpe"],
                     "BuyHold_return%": r["buy_and_hold"]["total_return_pct"], "BuyHold_Sharpe": r["buy_and_hold"]["sharpe"],
                     "Trades": r["n_trades"], "Beats_BH": "yes" if r["beats_bh"] else "no"})
        logger.info("%s %s strat %.1f%% vs B&H %.1f%%", symbol, model_name, r["strategy"]["total_return_pct"], r["buy_and_hold"]["total_return_pct"])
    df = pd.DataFrame(rows)
    save_dataframe(df, paths.tables / "backtest_results.csv")
    save_json({"cost_per_trade": COST, "model": model_name,
               "beats_buy_and_hold": int((df["Beats_BH"] == "yes").sum()), "stocks": len(df)},
              paths.results / "backtest_summary.json")
    return df


if __name__ == "__main__":
    df = run()
    print("\n=== Backtest: GRU long/flat vs buy-and-hold (0.1% cost, test set) ===")
    print(df.to_string(index=False))
