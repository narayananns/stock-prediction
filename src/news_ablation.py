from __future__ import annotations

"""Complete 2x4 news ablation — every model, with vs without FinBERT news.

Reads the market-only baseline reports (src.train_all) and the news-enhanced
reports (src.train_all_finbert) and builds a side-by-side comparison of next-day
Close accuracy for LSTM / GRU / Transformer / Hybrid, quantifying the effect of
adding financial-news sentiment for each architecture. Run after both trainings.
"""

from typing import Any

import pandas as pd

from .config import load_config
from .utils import ensure_directories, get_paths, load_json, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)
MODELS = ["LSTM", "GRU", "Transformer", "Hybrid"]


def build(config: dict[str, Any] | None = None) -> pd.DataFrame:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    rows = []
    for symbol in config["data"]["stocks"]:
        prefix = slugify_symbol(symbol)
        base = load_json(paths.results / f"{prefix}_evaluation_report.json")           # no news
        news = load_json(paths.results / f"{prefix}_all_finbert_evaluation_report.json")  # with news
        for m in MODELS:
            if m not in base or m not in news:
                continue
            b, n = base[m]["Close"], news[m]["Close"]
            rows.append({
                "Stock": symbol, "Model": m,
                "RMSE_no_news": round(b["RMSE"], 2), "RMSE_with_news": round(n["RMSE"], 2),
                "R2_no_news": round(b["R2"], 3), "R2_with_news": round(n["R2"], 3),
                "RMSE_delta": round(n["RMSE"] - b["RMSE"], 2),
                "news_helps": "yes" if n["RMSE"] < b["RMSE"] else "no",
            })
    df = pd.DataFrame(rows)
    save_dataframe(df, paths.tables / "news_ablation_2x4.csv")

    # Average effect per model + overall "how often does news help?"
    avg = df.groupby("Model")[["RMSE_no_news", "RMSE_with_news", "R2_no_news", "R2_with_news"]].mean().round(3).reset_index()
    save_dataframe(avg, paths.tables / "news_ablation_2x4_average.csv")
    summary = {
        "cases_news_helps": int((df["news_helps"] == "yes").sum()),
        "total_cases": int(len(df)),
        "per_model_helps": {m: int(((df["Model"] == m) & (df["news_helps"] == "yes")).sum()) for m in MODELS},
    }
    save_json(summary, paths.results / "news_ablation_2x4_summary.json")
    return df


if __name__ == "__main__":
    df = build()
    avg = df.groupby("Model")[["RMSE_no_news", "RMSE_with_news"]].mean().round(2)
    print("\n=== 2x4 News ablation — average Close RMSE (lower = better) ===")
    print(avg.to_string())
    helps = (df["news_helps"] == "yes").sum()
    print(f"\nNews improved accuracy in {helps}/{len(df)} model-stock cases.")
