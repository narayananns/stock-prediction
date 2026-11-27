from __future__ import annotations

"""Phase 6 — FinBERT financial-news sentiment (spec §6).

Scores each real headline collected in Phase 5 with FinBERT (ProsusAI/finbert),
producing positive/neutral/negative probabilities, a discrete label, and a net
``sentiment_score`` = positive - negative in [-1, 1]. Daily aggregation and the
merge with market features happen in Phase 7 (src/fusion). Real model outputs only.

The FinBERT weights (~440 MB) download once from the Hugging Face hub and cache.
"""

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from .config import load_config
from .utils import ensure_directories, get_paths, save_dataframe, save_json, setup_logging, slugify_symbol

logger = setup_logging(__name__)


@lru_cache(maxsize=1)
def _load_finbert(model_name: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    logger.info("Loading FinBERT model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    # Map class index -> lowercase label name using the model's own config.
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    return tokenizer, model, id2label


def score_headlines(headlines: list[str], model_name: str, batch_size: int = 32) -> pd.DataFrame:
    import torch

    tokenizer, model, id2label = _load_finbert(model_name)
    label_order = [id2label[i] for i in range(len(id2label))]  # e.g. ['positive','negative','neutral']

    records: list[dict[str, float]] = []
    for start in range(0, len(headlines), batch_size):
        batch = headlines[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=64)
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).numpy()
        for row in probs:
            scores = {label_order[i]: float(row[i]) for i in range(len(label_order))}
            records.append({
                "positive_score": scores.get("positive", 0.0),
                "neutral_score": scores.get("neutral", 0.0),
                "negative_score": scores.get("negative", 0.0),
                "sentiment_label": label_order[int(np.argmax(row))],
                "sentiment_score": scores.get("positive", 0.0) - scores.get("negative", 0.0),
            })
    return pd.DataFrame.from_records(records)


def score_all(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config()
    paths = ensure_directories(get_paths())
    model_name = config["news"]["finbert_model"]

    summary: dict[str, Any] = {"model": model_name, "stocks": {}}
    for symbol in config["data"]["stocks"]:
        prefix = slugify_symbol(symbol)
        news_path = paths.data_news / f"{prefix}_news.csv"
        if not news_path.exists():
            logger.warning("No news file for %s (%s) — skipping", symbol, news_path)
            continue
        news = pd.read_csv(news_path)
        logger.info("[%s] scoring %s headlines with FinBERT ...", symbol, len(news))
        scored = score_headlines(news["headline"].astype(str).tolist(), model_name)
        enriched = pd.concat([news.reset_index(drop=True), scored], axis=1)

        out_path = paths.data_news / f"{prefix}_news_scored.csv"
        save_dataframe(enriched, out_path)
        counts = enriched["sentiment_label"].value_counts().to_dict()
        summary["stocks"][symbol] = {
            "headlines": int(len(enriched)),
            "label_counts": {k: int(v) for k, v in counts.items()},
            "mean_sentiment_score": round(float(enriched["sentiment_score"].mean()), 4),
            "path": str(out_path.relative_to(paths.root)),
        }
        logger.info("[%s] labels=%s mean_score=%.4f", symbol, counts, enriched["sentiment_score"].mean())

    save_json(summary, paths.results / "sentiment_summary.json")
    return summary


if __name__ == "__main__":
    result = score_all()
    print(f"\nPhase 6 FinBERT sentiment (model: {result['model']}):")
    print(f"{'stock':13s} {'head':>5s}  {'pos':>5s} {'neu':>5s} {'neg':>5s}  {'mean_score':>10s}")
    for sym, info in result["stocks"].items():
        c = info["label_counts"]
        print(f"{sym:13s} {info['headlines']:5d}  {c.get('positive',0):5d} {c.get('neutral',0):5d} {c.get('negative',0):5d}  {info['mean_sentiment_score']:10.4f}")
