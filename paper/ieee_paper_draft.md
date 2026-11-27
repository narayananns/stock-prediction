# A Rigorous, Reproducible Study of Deep Learning, Market Context and FinBERT News Sentiment for Next-Day NSE Stock Forecasting

## Abstract
We present a reproducible, leakage-safe study of next-day forecasting for five NSE
equities that fuses historical prices, technical indicators, a broad market/macro
context set (index, volatility index, currency, commodities, global markets),
calendar and corporate-event features, and FinBERT financial-news sentiment. Unlike
much prior work that reports only inflated price-level R², we benchmark every model
against a **random-walk baseline** and evaluate **directional accuracy**, a trading
**backtest with transaction costs**, and **volatility** forecasting. Our central,
honestly reported result is a rigorous negative one: on next-day *direction*, no
model — LSTM, GRU, Transformer, a Hybrid LSTM–Transformer, gradient boosting, or an
ensemble — beats the random walk, even with 35 engineered features; directional
accuracy stays near 51%. However, the framework does extract genuine structure where
it exists: next-week **volatility is forecastable** (correlation up to 0.28, driven
by India VIX), and the directional signal yields **risk-adjusted trading value on a
subset of stocks**. FinBERT news sentiment improves the weakest model marginally.
All results come from real training runs; none are simulated.

## Keywords
Stock forecasting, market efficiency, LSTM, GRU, Transformer, FinBERT, directional accuracy, random-walk baseline, volatility forecasting.

## I. Introduction
Deep models are widely reported to "predict" stock prices with R² near 0.98, but on a
highly autocorrelated price series a trivial random walk achieves the same — so such
numbers measure autocorrelation, not skill. This paper asks the honest question: with
a broad, free, leakage-safe feature set and modern models, is next-day movement
predictable at all, and if not, what *is*? We contribute (i) a rigorous evaluation
protocol (random-walk baseline, directional accuracy, cost-aware backtest), (ii) a
comprehensive free feature set spanning market, macro, global, calendar, corporate-event
and news-sentiment factors, and (iii) an honest, reproducible account of what these
models can and cannot do.

## II. Related Work
Recurrent models (LSTM, GRU) capture short-range temporal structure and Transformers
model long-range dependencies via self-attention; hybrids combine them, and FinBERT
supplies domain news sentiment. A recurring weakness in the literature is evaluation on
price levels without a naive benchmark, which overstates apparent accuracy. We address
this directly by centring the analysis on skill relative to a random walk.

## III. Data and Features
Daily OHLCV for RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK (`.NS`) from Yahoo Finance,
2015-01-01 to 2025-12-31 (2,682 rows/stock after indicator warm-up). The feature set
(35 columns, all leakage-safe) comprises:
- **Technical (15):** OHLCV; SMA-20, EMA-20, RSI-14, MACD (+signal/hist), Bollinger bands, ATR.
- **Market/macro/global (10):** NIFTY return, India VIX, USD/INR, crude, and (lagged one day for time-zone safety) S&P 500, gold, US Dollar Index, US 10-year yield; plus same-session Nikkei and Hang Seng returns.
- **Calendar (5):** cyclic day-of-week and month, month-end flag.
- **Corporate events (5):** days-to-earnings, earnings-soon flag, days-since-earnings/dividend/split.
- **News:** real Times of India headlines (Kaggle archive, CC0) scored with FinBERT; daily-mean positive/neutral/negative/net sentiment, merged leakage-safely (day-T news → T+1). Coverage is sparse (3–22% of trading days) and documented.

## IV. Methodology
A MinMax scaler is fit on the training split only; sequences of 60 trading days feed
the models; the chronological split is 80/20 (2,085 train / 537 test). We model the
next-day **simple return** r(t+1)=Close(t+1)/Close(t)−1 (stationary) rather than the
price level, so R² measures real skill (a random walk scores ≈0). Models: LSTM(128→64),
GRU(128→64), Transformer (2 blocks, 4 heads), Hybrid LSTM→Transformer, an equal-weight
**ensemble** of these, and an **XGBoost** tabular baseline; Adam, MSE, 60 epochs, early
stopping, seed 42. A **Hybrid+FinBERT** variant fuses sentiment for the news ablation.

## V. Evaluation
Beyond RMSE/MAE/MAPE/R² we report: (a) comparison to a **random-walk baseline**
(predict tomorrow=today); (b) **directional accuracy** (% of up/down calls correct);
(c) a **long/flat backtest** with 0.1% cost vs buy-and-hold (total return, Sharpe,
max-drawdown); and (d) **volatility** forecasting (next-5-day realized volatility).

## VI. Results

**TABLE I. Random-walk baseline (price level, 5-stock mean).** Naive R²≈0.98,
RMSE lower than every model; **0 of 20 model–stock pairs beat the random walk**;
mean directional accuracy ≈ 51%.

**TABLE II. Directional accuracy on returns (5-stock mean).** LSTM 50.8%, GRU 51.7%,
Transformer 51.3%, Hybrid 50.8%, **Ensemble ≈ 51.5%**, XGBoost ≈ 48%. All near chance.

**TABLE III. Feature ablation.** Expanding from 15 technical features to the full 35
(market+macro+global+calendar+events) changes mean directional accuracy by −0.5 pts
(51.2%→50.6%): more features do **not** help next-day direction. Notably, the
corporate-event features (earnings-soon, days-to-earnings) rank among the top predictors
in the tree models, and India VIX is the single most important feature throughout — yet
none lifts direction above chance.

**TABLE IV. Trading backtest (GRU long/flat, 0.1% cost).** The strategy beats
buy-and-hold on total return for 2/5 stocks and on **risk-adjusted Sharpe for 3/5**
(e.g. ICICIBANK 1.81 vs 1.08) by sidestepping drawdowns — a real but inconsistent edge.

**TABLE V. Volatility forecasting.** Next-week realized volatility is genuinely
forecastable — correlation 0.10–0.28 across stocks (RELIANCE 0.28) — with **India VIX,
recent realized volatility and calendar month as top features**. This is the honest
counterpoint: the framework predicts *volatility*, not *direction*.

**TABLE VI. News ablation (2×4 — every model, with vs without FinBERT).** We trained a
news-fused variant of each architecture. News improved next-day Close accuracy in only
**9 of 20 model–stock cases (45%)**. Revealingly, it helped the *unstable* models most
(Hybrid 4/5 stocks; mean RMSE 615.9→433.7) but *hurt* the strongest model (GRU 1/5; mean
RMSE 46.9→58.5). Interpretation: FinBERT sentiment adds noise the accurate models do not
need, while occasionally stabilising the weak ones — so news provides **no reliable,
consistent improvement** for next-day forecasting, only a stock- and model-dependent effect.

## VII. Discussion
The consistent picture — random walk unbeaten, ~51% direction, no gain from 35 features
or gradient boosting — is a textbook confirmation of **weak-form market efficiency** for
next-day returns, reported openly rather than obscured by price-level R². The genuinely
useful signals are second-order: volatility (predictable, VIX-driven) and risk-adjusted
timing (positive Sharpe on some names). This reframes the practical value of such systems
from "price oracles" to **risk- and regime-aware decision support**.

## VIII. Deployment
An interactive Streamlit dashboard exposes overview, OHLC candlesticks, indicators,
FinBERT-scored news, next-day forecasts (explicitly labelled *model forecast*, with a
random-walk reality-check panel), actual-vs-predicted, model comparison and news impact.
A live-data tier refreshes to the current day (auto daily), while the 2015–2025 corpus
stays frozen for reproducibility. The system runs entirely on free resources.

## IX. Conclusion
Fusing prices, a broad free market/macro/global/calendar/event feature set and FinBERT
news sentiment with modern deep and tree models, we show — rigorously and reproducibly —
that next-day NSE direction is not predictable beyond a random walk, while volatility is,
and directional timing offers inconsistent risk-adjusted value. The contribution is an
honest, benchmarked framework and a clear delineation of what deep learning can and
cannot deliver for daily equity forecasting.

### Limitations
Sparse, outlet-limited free news (ends mid-2023); free-only scope excludes FII/DII flows
and options data; single chronological split; results are stock- and period-dependent.
Not investment advice.

### Future Work
Walk-forward evaluation, multi-day and volatility-targeted models (GARCH/deep-vol),
uncertainty/quantile forecasts, event-window study around earnings, and modern
architectures (TFT, Informer, PatchTST).

## References
[1] S. Hochreiter, J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, 1997.
[2] K. Cho et al., "RNN Encoder–Decoder," *EMNLP*, 2014.
[3] A. Vaswani et al., "Attention Is All You Need," *NeurIPS*, 2017.
[4] E. F. Fama, "Efficient Capital Markets," *Journal of Finance*, 1970.
[5] T. Fischer, C. Krauss, "Deep learning with LSTM for financial market predictions," *EJOR*, 2018.
[6] D. Araci, "FinBERT," arXiv:1908.10063, 2019.
[7] T. Chen, C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *KDD*, 2016.
[8] Yahoo Finance via `yfinance`; Times of India headlines (Kaggle, CC0).
