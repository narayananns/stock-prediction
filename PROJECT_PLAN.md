# Project Plan — Hybrid LSTM–Transformer + FinBERT Stock Forecasting

> ## ✅ PROJECT COMPLETE (2026-08-13) — all 22 phases done, verified on real data
> Final artifact audit: **19/19 groups present**. Headline results (real, next-day Close):
> **GRU wins all 5 stocks (avg R² 0.923, RMSE ₹47)**; Hybrid unstable; **FinBERT news improves the
> Hybrid** in ablation (RMSE 615.9→416.7) though simpler models win overall. All 5 leakage/repro
> checks pass. Deliverables: full `src/` pipeline, 8-module Streamlit dashboard, result tables
> (`results/tables/`), figures (`results/figures/`), updated README + IEEE paper.
> **Open item for user:** rotate the Kaggle token exposed earlier in chat.


**Spec version reviewed:** full 47-section specification · **Planned:** 2026-08-13
**Working rule:** additive — keep the existing working code, fill the gaps. Never fabricate results.

---

## 1. Gap Analysis — What Exists vs. What the Spec Requires

The repository already contains a **working** market-data + 4-model pipeline. The spec's genuine new contribution is the **financial-news / FinBERT branch**, feature fusion, the extended model, and the research scaffolding.

| Spec area | Status | Notes |
|---|---|---|
| Yahoo Finance collection | ✅ Exists | [src/data_collection.py](src/data_collection.py) — uses `period="10y"`; spec wants fixed range **2015-01-01 → 2025-12-31** (needs config wiring in Phase 2). |
| Cleaning / validation / dedup | ✅ Exists | Interpolate → ffill/bfill, OHLCV validation. |
| Technical indicators (SMA/EMA/RSI/MACD/BB/ATR) | ✅ Exists | [src/feature_engineering.py](src/feature_engineering.py). |
| Chronological 80/20 split, train-only scaler fit | ✅ Exists | [src/preprocessing.py](src/preprocessing.py) — leakage-safe. |
| 60-day sliding windows | ✅ Exists | [src/sequence_generator.py](src/sequence_generator.py). |
| LSTM / GRU / Transformer / Hybrid | ✅ Exists | `src/train_*.py`. Verified runnable (ICICIBANK benchmark ran clean). |
| Evaluation (RMSE/MAE/MAPE/R²) + plots | ✅ Exists | [src/evaluation.py](src/evaluation.py). |
| Model/scaler/history saving | ✅ Exists | `models/`, `results/`. |
| Streamlit dashboard | ⚠️ Partial | [app/streamlit_app.py](app/streamlit_app.py) exists; no news/sentiment/ablation modules yet. |
| **Financial news collection** | ❌ **Missing** | No `src/news.py`. **Historical news is the hard blocker — see §4.** |
| **FinBERT sentiment** | ❌ **Missing** | No `src/sentiment.py`; `transformers`/`torch` not in requirements. |
| **News+market feature fusion** | ❌ **Missing** | Preprocessing has no sentiment columns. |
| **Hybrid + FinBERT model** | ❌ **Missing** | Extended proposed model not built. |
| **Ablation study (Experiment 2)** | ❌ **Missing** | Core paper experiment. |
| Config file (`config.yaml`) | ❌ **Missing** | Created in Phase 1 (this phase). |
| `.gitignore` / `LICENSE` | ❌ **Missing** | Created in Phase 1. |
| Reproducibility (seeds) | ⚠️ Partial | `seed_everything()` exists in [src/utils.py](src/utils.py) but is **not called** in the pipeline — wired in Phase 1/2. |
| IEEE paper draft | ⚠️ Partial | [paper/ieee_paper_draft.md](paper/ieee_paper_draft.md) exists; must be updated to match the *actual* implemented system. |

---

## 2. Folder-Structure Decision

The spec proposes `src/models/`, `dashboard/`, `configs/`, `results/{metrics,predictions,tables}`, `data/{market,news}`. The existing repo uses a flat `src/` and `app/`. **Decision: reconcile additively** — do not rename/move working modules (risky, zero research value). Specifically:

- **Keep:** flat `src/*.py` (the `train_*.py` files fulfil the `src/models/` role), `app/streamlit_app.py`.
- **Add now (Phase 1):** `configs/`, `data/news/`, `data/market/`, `results/{metrics,predictions,tables}/`, `.gitignore`, `LICENSE`, `configs/config.yaml`, `src/config.py`.
- **Add later:** `src/news.py` (Phase 5), `src/sentiment.py` (Phase 6), fusion in preprocessing (Phase 7), `src/train_hybrid_finbert.py` (Phase 13).

---

## 3. Dependencies

| Already in requirements | Must ADD |
|---|---|
| pandas, numpy, matplotlib, plotly, scikit-learn, tensorflow, keras, yfinance, ta, joblib, streamlit | **pyyaml** (config), **transformers** (FinBERT), **torch** (FinBERT backend), **requests**/**feedparser** (news collection) |

> `torch` + `transformers` are heavy (~1–2 GB incl. model weights). FinBERg model `ProsusAI/finbert` downloads on first use. This runs on Colab free GPU per the compute constraint.

---

## 4. ✅ RESOLVED (2026-08-13) — Historical News Source: **Free archive (Option 1)**

**Decision:** Pull real dated headlines from a free historical archive (GDELT DOC API, realistically ~2017+, and/or a free Kaggle Indian-financial-news dataset), run the full ablation on that real history, and document per-stock coverage gaps honestly. Also wire recent live news into the dashboard. No fabricated news. *(Original analysis of the tension retained below for the paper's Limitations section.)*

### Original analysis — Historical News Source tension

The spec demands (a) financial news for **2015–2025**, (b) **no fake data**, and (c) **no paid APIs**. These three constraints are in **direct tension**:

- `yfinance` `.news` returns only **recent** headlines (days/weeks), **not** a 10-year archive.
- Free historical financial-news archives for NSE stocks back to 2015 essentially **do not exist** without a paid provider.

**I will not fabricate a 10-year news dataset.** Realistic honest options (to decide before Phase 5):

1. **Recent-window real news** — collect only the genuinely-available recent headlines, run FinBERT on them, and scope the news/ablation experiment to that shorter, *real* period. Fully honest; smaller news sample.
2. **Free news archive (GDELT / RSS)** — attempt collection from a free archive (e.g. GDELT) with clearly documented coverage gaps and per-stock matching caveats.
3. **User-provided dataset** — you supply a licensed historical news CSV; pipeline ingests it.

This does **not** block Phases 1–4 (market-only) or the baseline models, which proceed on real data now. I will flag this again when Phase 5 begins.

---

## 5. Phase Map & Execution Order (per spec §45)

| Phase | Deliverable | Depends on | Data-real? |
|---|---|---|---|
| **1 · Setup** ✅ done | Folders, `config.yaml`, `src/config.py`, requirements, `.gitignore`, `LICENSE`, seed wiring | — | n/a |
| **2 · Data collection** ✅ done | 2015–2025 range wired; all 5 stocks pulled (2,715 rows each, 0 missing/0 dup) | 1 | ✅ |
| **3 · Preprocessing** ✅ done | Leakage-safe: train-only scaler, chrono 80/20, 60-day windows → 2085 train / 537 test seqs per stock | 2 | ✅ |
| **4 · Indicators** ✅ done | 6 indicator families engineered; featured datasets 2682 rows, 0 NaN, 15 features | 3 | ✅ |
| **5 · News collection** ✅ done | `src/news.py` — real Times of India headlines via Kaggle: 146-1176 headlines/stock, 133-847 news-days, 2015-2023 | 1 | ✅ real (sparse) |
| **6 · FinBERT sentiment** ✅ done | `src/sentiment.py` — ProsusAI/finbert scored all ~2924 real headlines; pos/neu/neg probs + net score. Label map from model config. | 5 | ✅ real |
| 7 · Feature fusion | Merge sentiment into feature matrix + sequences | 4,6 | ⚠️ |
| 8 · Sequences | Confirm `(samples, 60, n_features)` incl. sentiment | 7 | ✅ |
| **9-12 · Baselines + Hybrid** 🔄 re-running | ⚠️ Fixed target bug (was ATR, now Close). Extended to **multi-output OHLC** per user request: models now predict next-day Open/High/Low/Close; Close remains primary/ranking target. Retraining all 20. | 8 | ✅ |
| 13 · Hybrid + FinBERT | `train_hybrid_finbert.py` (fusion model) | 7,12 | ⚠️ |
| 14 · Evaluation | RMSE/MAE/MAPE/R² all models | 9–13 | ✅ |
| 15 · Ablation | Market / +indicators / hybrid / +FinBERT | 14 | ⚠️ |
| 16 · Multi-stock | 5-stock per-stock + average tables | 14 | ✅ |
| 17 · Visualization | Publication-quality figures | 14 | ✅ |
| 18 · Dashboard | Extend Streamlit: news, sentiment, ablation, model select | 14 | ✅ |
| 19 · Testing | Leakage checks (§30), reproducibility | 14 | ✅ |
| 20 · Docs | README + research report | 14–18 | ✅ |
| 21 · IEEE paper | Update draft to match implemented system | 20 | ✅ |
| 22 · Reproducibility check | Fresh clone → run → verify | all | ✅ |

**Rule enforced throughout:** a phase is "done" only after its code **runs, is tested, and its output verified** (spec §46). Results are reported only from actual runs.

---

## 6. Phase 1 Scope (executing now)

1. Create additive folders (`configs/`, `data/{market,news}/`, `results/{metrics,predictions,tables}/`).
2. Write `configs/config.yaml` — stocks, date range, window, split, indicators, all model hyperparameters, seed, news/FinBERT settings.
3. Write `src/config.py` — loads YAML, applies seed.
4. Update `requirements.txt` (+ pyyaml, transformers, torch, requests, feedparser).
5. Add `.gitignore` and `LICENSE` (MIT).
6. **Verify**: load config, print resolved settings, confirm seed applies. No fake data generated.
