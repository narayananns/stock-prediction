from __future__ import annotations

"""Phase 17 — publication-quality figures (spec §22, §35).

Generates consolidated research figures from real artifacts:
  - fig_model_comparison_avg.png : average Close RMSE/MAE/MAPE by model
  - fig_ablation.png             : ablation arms A-D average RMSE (if available)
  - fig_sentiment_<stock>.png    : sentiment distribution + monthly trend
Per-model actual-vs-predicted PNGs are already emitted during evaluation.
Only real, saved data is plotted; missing inputs are skipped with a log note.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import load_config
from .make_tables import BASE_MODELS, build_tables
from .utils import ensure_directories, get_paths, save_matplotlib_figure, setup_logging, slugify_symbol

logger = setup_logging(__name__)


def fig_model_comparison(config, paths) -> None:
    tabs = build_tables(config)
    close = tabs["full"][tabs["full"]["Target"] == "Close"]
    if close.empty:
        logger.warning("No Close metrics — skipping model comparison figure")
        return
    avg = close.groupby("Model")[["RMSE", "MAE", "MAPE"]].mean()
    order = [m for m in BASE_MODELS + ["Hybrid + FinBERT"] if m in avg.index]
    avg = avg.reindex(order)
    fig, ax = plt.subplots(figsize=(10, 5))
    avg.plot(kind="bar", ax=ax)
    ax.set_title("Average Next-Day Close Error by Model (5 NSE stocks, 2015-2025)")
    ax.set_ylabel("Error"); ax.set_xlabel("Model")
    ax.grid(True, axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    save_matplotlib_figure(fig, paths.figures / "fig_model_comparison_avg.png")


def fig_ablation(config, paths) -> None:
    abl = paths.tables / "ablation_study_average.csv"
    if not abl.exists():
        logger.info("No ablation table yet — skipping ablation figure")
        return
    df = pd.read_csv(abl)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(df["Config"], df["RMSE"], color=["#8d99ae", "#5c677d", "#0f4c5c", "#9b2226"][: len(df)])
    ax.set_title("Ablation — Average Close RMSE by Configuration")
    ax.set_ylabel("RMSE"); ax.grid(True, axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    save_matplotlib_figure(fig, paths.figures / "fig_ablation.png")


def fig_sentiment(symbol, paths) -> None:
    prefix = slugify_symbol(symbol)
    path = paths.data_news / f"{prefix}_news_scored.csv"
    if not path.exists():
        return
    news = pd.read_csv(path)
    news["date"] = pd.to_datetime(news["date"], errors="coerce")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4))
    counts = news["sentiment_label"].value_counts()
    palette = {"positive": "#2ca02c", "neutral": "#9e9e9e", "negative": "#d62728"}
    a1.bar(counts.index, counts.values, color=[palette.get(x, "#888888") for x in counts.index])
    a1.set_title(f"{symbol} — FinBERT sentiment distribution")
    monthly = news.set_index("date")["sentiment_score"].resample("ME").mean()
    a2.plot(monthly.index, monthly.values, color="#0f4c5c")
    a2.axhline(0, color="grey", ls="--", lw=1)
    a2.set_title(f"{symbol} — monthly mean sentiment")
    a2.grid(True, alpha=0.3)
    save_matplotlib_figure(fig, paths.figures / f"fig_sentiment_{prefix}.png")


def generate_all(config: dict[str, Any] | None = None) -> None:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    fig_model_comparison(config, paths)
    fig_ablation(config, paths)
    for symbol in config["data"]["stocks"]:
        fig_sentiment(symbol, paths)
    logger.info("Visualizations written to %s", paths.figures)


if __name__ == "__main__":
    generate_all()
    print("Phase 17 figures generated to results/figures/")
