# Hybrid LSTM–Transformer with FinBERT for Next-Day Stock Forecasting

A reproducible, research-oriented system that forecasts the **next-day OHLC prices** of five
NSE stocks from historical market data, technical indicators, and **FinBERT financial-news
sentiment**, and compares a Hybrid LSTM–Transformer against LSTM, GRU and Transformer baselines.

> **Scope & honesty:** Built for an IEEE paper. All metrics in this repo come from real training
> runs on real data — nothing is fabricated. Where data is limited (financial news), the
> limitation is documented rather than hidden. Research/education only; **not investment advice.**

---

## 1. Problem & Objectives
Historical price alone misses external events (announcements, macro/geopolitical news, sentiment).
This project fuses **market data + technical indicators + FinBERT news sentiment** and asks:
*does news sentiment improve next-day price forecasting?* — answered by an ablation study on real data.

## 2. Architecture
```
Yahoo Finance OHLCV ─┐
Technical indicators ─┼─► 60-day windows ─► [LSTM | GRU | Transformer | Hybrid] ─► next-day OHLC
FinBERT news sentiment┘         (Hybrid+FinBERT fuses sentiment into the feature matrix)
```
The **Hybrid** runs an LSTM (short-term) whose output feeds a Transformer encoder (long-range
self-attention). **Hybrid + FinBERT** concatenates 4 daily sentiment features onto the 15 market
features (feature-level fusion) before windowing.

## 3. Dataset
- **Market:** Yahoo Finance via `yfinance`, RELIANCE/TCS/INFY/HDFCBANK/ICICIBANK (`.NS`), **2015-01-01 → 2025-12-31**, daily (2,715 rows/stock; 2,682 after indicator warm-up).
- **Target:** next-day **Open, High, Low, Close** (multi-output). Close is the primary/ranking target. `Adj Close` retrieved but **not** used as a feature.
- **News:** real dated headlines from the **Times of India archive** (Kaggle `therohk/india-headlines-news-dataset`, CC0), filtered per company, 2015–2023.

## 4. Feature Engineering (15 features)
OHLCV + SMA-20, EMA-20, RSI-14, MACD (+signal/hist), Bollinger Bands (upper/middle/lower), ATR-14.

## 5. News Integration & FinBERT
Headlines → FinBERT (`ProsusAI/finbert`) → positive/neutral/negative probabilities + net
`sentiment_score` (pos−neg) → **daily mean** aggregation → merged onto trading days (news-less days
= neutral 0). **Leakage-safe:** day *T* sentiment only informs the *T+1* forecast.

> **News coverage caveat (documented):** free NSE news is sparse. Per-trading-day coverage ranges
> from ~22% (RELIANCE) down to ~3% (ICICIBANK); the archive ends mid-2023. The ablation is
> interpreted in light of this.

## 6. Models & Training
Adam, MSE loss, 60 epochs, batch 32, EarlyStopping + ReduceLROnPlateau, `shuffle=False`, seed 42.
Chronological 80/20 split; MinMax scaler **fit on train only**.

## 7. Results (real — the honest, benchmarked story)

**The headline finding is a rigorous negative result.** On next-day *price levels* R² looks
great (GRU 0.92) but that is an illusion: a **random-walk baseline (tomorrow = today) scores
R² ≈ 0.98 and beats every model** — 0 of 20 model–stock pairs beat it (`results/tables/naive_comparison.csv`).

Evaluated honestly on **returns + directional accuracy**:

| Model | Mean directional accuracy |
|---|---|
| Random walk (benchmark) | 50% by construction |
| LSTM / GRU / Transformer / Hybrid | ~50.8 / 51.7 / 51.3 / 50.8% |
| Ensemble (4 models) | ~51.5% (most robust) |
| XGBoost (35 features) | ~48% |

**Adding all 35 free features (market, macro, global, calendar, corporate events) did not help**
direction (51.2% → 50.6%). This is weak-form market efficiency, demonstrated rather than hidden.

**What IS predictable / valuable:**
- **Volatility** — next-week realized vol is forecastable (corr up to 0.28, India-VIX-driven) — `results/tables/volatility_results.csv`.
- **Risk-adjusted timing** — the GRU long/flat strategy beats buy-and-hold on Sharpe for 3/5 stocks after 0.1% costs — `results/tables/backtest_results.csv`.
- **News (full 2×4 ablation)** — a FinBERT variant of *every* model was trained. News improved accuracy in only **9/20 cases**; it helped the unstable Hybrid (4/5) but hurt the best model GRU (1/5) — sentiment adds noise the strong models don't need. `results/tables/news_ablation_2x4.csv`.

### Ablation — does news help? (average Close across 5 stocks)

| Arm | Configuration | RMSE (₹) | R² |
|---|---|---|---|
| A | LSTM + market only | **76.1** | **0.771** |
| B | LSTM + technical indicators | 152.6 | 0.142 |
| C | Hybrid LSTM–Transformer | 615.9 | −8.123 |
| D | **Hybrid + FinBERT** | 416.7 | −6.880 |

**Two honest findings:** (1) **FinBERT news improves the Hybrid** — arm D beats arm C (RMSE
615.9 → 416.7, R² −8.12 → −6.88), so news sentiment helps *directionally*. (2) But **simpler models
win overall**: market-only LSTM (arm A, R² 0.77) and the GRU baseline dominate; adding indicators or
attention did not help here. News improvement is also uneven across stocks — it helps most where
coverage is denser and can hurt where news is very sparse (ICICIBANK, ~3% coverage). See
`results/tables/ablation_study.csv` for per-stock detail.

## 8. Dashboard (Streamlit)
`streamlit run app/streamlit_app.py` — 8 modules: Overview, Historical candlestick, Technical
Indicators, Financial News (FinBERT), Prediction (next-day OHLC candle), Actual vs Predicted,
Model Comparison, News Impact (sentiment distribution/trend + ablation).

## 9. Installation
```bash
python -m venv .venv && .venv/Scripts/activate   # Windows
pip install -r requirements.txt
```
News collection needs a Kaggle API token (`KAGGLE_API_TOKEN` env var or `~/.kaggle/`).

## 10. Reproduce (end-to-end)
```bash
python -m src.collect_all          # Phase 2  — download 5 stocks 2015-2025
python -m src.build_features       # Phase 3-4 — indicators + preprocessing
python -m src.news                 # Phase 5  — collect headlines (needs Kaggle token)
python -m src.sentiment            # Phase 6  — FinBERT scoring
python -m src.fusion               # Phase 7  — daily sentiment + market fusion
python -m src.train_all            # Phase 9-12 — LSTM/GRU/Transformer/Hybrid (OHLC)
python -m src.train_hybrid_finbert # Phase 13 — Hybrid + FinBERT
python -m src.ablation             # Phase 15 — ablation study
python -m src.make_tables          # Phase 16 — result tables
python -m src.visualization        # Phase 17 — figures
python -m src.checks               # Phase 19 — leakage/reproducibility checks
# --- rigour & enhancement modules ---
python -m src.naive_baseline       # random-walk benchmark + directional accuracy
python -m src.train_returns        # honest returns-mode models
python -m src.market_context       # market/macro/global/calendar enrichment (needs network)
python -m src.corporate_events     # earnings/dividend/split features (needs network)
python -m src.train_enriched_returns  # full 35-feature returns models
python -m src.ensemble             # ensemble of full-feature models
python -m src.train_xgboost        # gradient-boosting baseline + feature importance
python -m src.train_volatility     # volatility forecasting (the predictable target)
python -m src.backtest             # trading backtest vs buy-and-hold (with costs)
python -m src.refresh_live         # refresh dashboard data to today (live tier)
```
All settings live in `configs/config.yaml`.

## 11. Limitations
Markets are noisy and only partly predictable; free news is sparse and outlet-limited (broad keyword
matching adds noise; archive ends mid-2023); FinBERT sentiment ≠ market reaction; performance varies
by stock; the Transformer/Hybrid need more tuning for stable multi-output regression. A forecasting
tool, not a guarantee.

## 12. Future Work
Real-time news streaming, social-media sentiment, macro indicators, multi-day/portfolio forecasting,
and modern time-series models (TFT, Informer, PatchTST).

## Project layout
`src/` pipeline modules · `app/streamlit_app.py` dashboard · `configs/config.yaml` · `data/` ·
`models/` · `results/{tables,figures,metrics}` · `paper/` IEEE draft · `PROJECT_PLAN.md` phase tracker.
