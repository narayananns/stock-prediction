# Project Review — Hybrid LSTM-Transformer Stock Forecasting

**Reviewed:** 2026-07-20 · **Run symbol:** `ICICIBANK.NS` · **Command:** `python main.py --symbol ICICIBANK.NS --period 10y --benchmark` · **Exit code:** 0

---

## 1. What This Project Does

A research-oriented pipeline that predicts the **next-day closing price** of NSE stocks using historical OHLCV data + technical indicators, comparing four deep-learning models. Built in Python with a Streamlit dashboard.

**End-to-end flow:**

```
Yahoo Finance download  →  clean / validate OHLCV  →  add 10 technical indicators
   →  MinMax scale + 60-day sequence windows  →  train 4 models  →  evaluate & compare
```

Orchestrated by [main.py](main.py) → `run_pipeline()`.

---

## 2. Tech Stack / Libraries Used

| Purpose | Library |
|---|---|
| Data download | `yfinance` |
| Data handling | `pandas`, `numpy` |
| Technical indicators | `ta` |
| Scaling / metrics | `scikit-learn` (`MinMaxScaler`) |
| Deep learning | `tensorflow` / `keras` |
| Visualization | `matplotlib`, `plotly` |
| Dashboard | `streamlit` |
| Persistence | `joblib` (scaler), `.keras` (models) |

Python **3.11.9**. Full list in [requirements.txt](requirements.txt).

---

## 3. Data

- **Source:** Yahoo Finance, 10-year period (`2016-06-06` → `2026-06-05`).
- **Rows after cleaning:** 2,472 · 0 missing values · 0 duplicates ([quality report](results/icicibank_ns_data_quality_report.json)).
- **Cleaning** ([src/data_collection.py](src/data_collection.py)): linear interpolation → forward/back fill, OHLCV validation, duplicate removal, chronological sort.
- **Feature engineering** ([src/feature_engineering.py](src/feature_engineering.py)) — 10 indicators added:
  SMA 20, EMA 20, RSI 14, MACD (+ Signal + Histogram), Bollinger Bands (Upper/Middle/Lower), ATR 14.
- **Final feature set:** 15 columns (5 OHLCV + 10 indicators).

---

## 4. Preprocessing ([src/preprocessing.py](src/preprocessing.py))

| Parameter | Value |
|---|---|
| Lookback window | **60 days** |
| Features per step | 15 |
| Sequence shape | `(60, 15)` |
| Train/test split | **80 / 20**, chronological (split at row 1951) |
| Scaler | `MinMaxScaler`, **fit on train only** ✅ |
| Target | next-day scaled `Close` (index 3) |

Good practice: scaler is fit on the training set only, and the split preserves time order — no shuffling of sequences (`shuffle=False`).

---

## 5. Models

All models: **Adam** optimizer, **MSE** loss, MAE metric, up to **60 epochs**, batch size **32**, with `EarlyStopping (patience=12, restore best)` + `ReduceLROnPlateau (patience=6, factor=0.5)` ([src/model_utils.py](src/model_utils.py)).

| Model | Architecture | Params | File |
|---|---|---|---|
| **LSTM** | LSTM(128) → LSTM(64) → Dense(32) → Dense(1) | 125,249 | [train_lstm.py](src/train_lstm.py) |
| **GRU** | GRU(128) → GRU(64) → Dense(32) → Dense(1) | ~112k | [train_gru.py](src/train_gru.py) |
| **Transformer** | Dense(64) → PositionalEncoding → 2× encoder blocks (4 heads, ff=128) → GAP → Dense(64) → Dense(1) | — | [train_transformer.py](src/train_transformer.py) |
| **Hybrid** | LSTM(64) → Dense(64) → PositionalEncoding → 1× encoder block (4 heads) → GAP → Dense(32) → Dense(1) | 76,801 | [train_hybrid.py](src/train_hybrid.py) |

The **Hybrid** is the project's headline model — it runs an LSTM to capture sequential dependencies, then feeds the output into a Transformer encoder (self-attention) for long-range context.

---

## 6. Results (this run — ICICIBANK.NS)

Metrics on the held-out test set (prices in ₹), sorted best → worst by RMSE:

| Model | MAE ↓ | RMSE ↓ | MAPE ↓ | R² ↑ | Epochs run |
|---|---|---|---|---|---|
| **GRU** 🏆 | **33.31** | **43.95** | **4.30%** | **0.905** | 60 |
| LSTM | 118.47 | 143.35 | 14.63% | −0.008 | 15 (early stop) |
| Hybrid | 117.39 | 148.70 | 14.96% | −0.085 | 16 (early stop) |
| Transformer | 129.35 | 157.09 | 16.11% | −0.210 | 25 (early stop) |

Source: [evaluation_report.json](results/icicibank_ns_evaluation_report.json) · [model_comparison.csv](results/icicibank_ns_model_comparison.csv).

### Key observations

- **GRU is the clear winner** this run: ~4.3% error, R² = 0.90 — it tracks the actual price closely.
- **LSTM, Transformer, and Hybrid effectively failed** (R² ≈ 0 or negative → no better than predicting the mean). They early-stopped after 15–25 epochs while GRU trained the full 60.
- Negative R² for the flagship **Hybrid** model is the headline problem — despite the paper's premise, it did *not* beat the simpler GRU here.

---

## 7. Review — Strengths & Concerns

### Strengths
- Clean, modular `src/` layout — one file per stage, reusable `PreprocessingArtifacts` dataclass.
- Time-series-safe practices: chronological split, scaler fit on train only, `shuffle=False`.
- Reproducible artifacts: model summaries, training histories, quality reports, and figures all saved to `results/`.
- Sensible callbacks (early stopping + LR reduction) and a proper multi-model benchmark harness.

### Concerns / Recommendations
1. **Result instability.** Three of four models score R² ≤ 0, and the flagship Hybrid underperforms GRU. Runs are also non-deterministic — **set random seeds** (`tf`, `numpy`) for reproducible comparisons.
2. **Predicting the raw price, not returns.** Forecasting next-day *price* on a trending series makes R² a weak signal (a naïve "predict yesterday's close" baseline is very strong). Consider predicting **returns / log-returns** and adding that **naïve baseline** to the comparison table.
3. **No walk-forward validation.** A single 80/20 split can flatter or punish a model by luck of the regime. Consider rolling/expanding-window backtests.
4. **README drift.** README mentions a `--single-model` flag, but the actual CLI flag is `--benchmark` (see [main.py:81](main.py#L81)). Worth aligning the docs.
5. **Feature leakage check.** Indicators are computed on the full series before the split; since they're causal (backward-looking) this is fine, but worth a documented note.

---

## 8. Generated Artifacts (this run)

- **Models:** `models/icicibank_ns_{lstm,gru,transformer,hybrid}_model.keras` + `icicibank_ns_stock_scaler.joblib`
- **Figures:** `results/figures/icicibank_ns_*` — historical close, volume, SMA/EMA, RSI, MACD, correlation heatmap, per-model actual-vs-predicted, and `model_comparison_chart.png`
- **Reports:** evaluation report, comparison CSV, per-model training histories & summaries, data quality report

---

## 9. How to Reproduce

```bash
# Full 4-model benchmark for one symbol
python main.py --symbol ICICIBANK.NS --period 10y --benchmark

# Single model only
python main.py --symbol RELIANCE.NS --period 10y --model Hybrid

# Data collection only
python main.py --symbol TCS.NS --period 10y --collect-only

# Dashboard
streamlit run app/streamlit_app.py
```

---

*Bottom line: the pipeline is well-engineered and runs cleanly, but the modeling results are inconsistent — GRU excels while the flagship Hybrid does not. Before treating this as a research conclusion, add seeded runs, a naïve baseline, and walk-forward validation.*
