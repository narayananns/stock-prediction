from __future__ import annotations

# Streamlit research dashboard (spec §23-24, §43).
# Modules: Overview, Historical Price (candlestick), Technical Indicators,
# Financial News, Prediction (next-day Close), Actual vs Predicted, Model
# Comparison, News Impact. Reads artifacts produced by the pipeline; nothing is
# fabricated — panels that lack a trained model/report say so explicitly.
# NOTE: kept as a comment (not a triple-quoted string) so Streamlit's magic
# display does not render it on the page.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.config import load_config
from src.fusion import SENTIMENT_COLUMNS
from src.utils import ensure_directories, get_paths, load_joblib, load_json, slugify_symbol

st.set_page_config(page_title="Hybrid LSTM-Transformer + FinBERT Forecasting", page_icon="📈", layout="wide")

CFG = load_config()
PATHS = ensure_directories(get_paths())
SYMBOLS = CFG["data"]["stocks"]
FEATURE_COLUMNS = CFG["indicators"]["feature_columns"]
FUSED_COLUMNS = FEATURE_COLUMNS + SENTIMENT_COLUMNS
TARGET_COLUMNS = CFG["preprocessing"]["target_columns"]
LOOKBACK = CFG["preprocessing"]["lookback"]
BASE_MODELS = ["LSTM", "GRU", "Transformer", "Hybrid"]
NEWS_MODELS = ["lstm_finbert", "gru_finbert", "transformer_finbert", "hybrid_finbert"]
ALL_MODELS = BASE_MODELS + NEWS_MODELS
MODEL_LABELS = {
    "lstm_finbert": "LSTM + FinBERT", "gru_finbert": "GRU + FinBERT",
    "transformer_finbert": "Transformer + FinBERT", "hybrid_finbert": "Hybrid + FinBERT",
}


def label_of(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def prefix_of(symbol: str) -> str:
    return slugify_symbol(symbol)


@st.cache_data(show_spinner=False)
def load_featured(symbol: str) -> tuple[pd.DataFrame, bool]:
    """Prefer the live feed (data/market, up to today) over the frozen corpus.

    Returns (dataframe, is_live). The frozen 2015-2025 corpus is the fallback
    so the app works even before a live refresh has been run.
    """
    live = PATHS.data_market / f"{prefix_of(symbol)}_latest_featured.csv"
    frozen = PATHS.data_processed / f"{prefix_of(symbol)}_featured.csv"
    path, is_live = (live, True) if live.exists() else (frozen, False)
    if not path.exists():
        return pd.DataFrame(), False
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df, is_live


@st.cache_data(show_spinner=False)
def load_news(symbol: str) -> pd.DataFrame:
    """Historical archive news (2015-2023) — used for long-run sentiment analysis."""
    path = PATHS.data_news / f"{prefix_of(symbol)}_news_scored.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")


@st.cache_data(show_spinner=False)
def load_live_news(symbol: str) -> pd.DataFrame:
    """Current headlines (Yahoo Finance + FinBERT) — refreshed via `python -m src.live_news`."""
    path = PATHS.data_news / f"{prefix_of(symbol)}_live_news.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")


@st.cache_data(show_spinner=False)
def load_eval_report(symbol: str) -> dict:
    path = PATHS.results / f"{prefix_of(symbol)}_evaluation_report.json"
    return load_json(path) if path.exists() else {}


@st.cache_data(show_spinner=False)
def load_hybrid_finbert_report(symbol: str) -> dict:
    path = PATHS.results / f"{prefix_of(symbol)}_hybrid_finbert_evaluation_report.json"
    return load_json(path) if path.exists() else {}


# ----------------------------- Modules -----------------------------------

def module_overview(symbol: str) -> None:
    df, is_live = load_featured(symbol)
    st.markdown(f"### {symbol} — Overview")
    if df.empty:
        st.warning("No processed data yet. Run the data pipeline (Phases 2-4).")
        return
    last, prev = df.iloc[-1], df.iloc[-2]
    change = last["Close"] - prev["Close"]
    pct = 100 * change / prev["Close"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest Close", f"₹{last['Close']:,.2f}", f"{change:+,.2f} ({pct:+.2f}%)")
    c2.metric("Previous Close", f"₹{prev['Close']:,.2f}")
    c3.metric("Data Range", f"{df['Date'].min():%Y-%m-%d}")
    c4.metric("→", f"{df['Date'].max():%Y-%m-%d}")
    feed = "🟢 live feed (up to today)" if is_live else "🔵 frozen research corpus (2015-2025)"
    st.caption(f"{len(df):,} trading days · {feed} · target: next-day {', '.join(TARGET_COLUMNS)}")


def module_historical(symbol: str) -> None:
    df, is_live = load_featured(symbol)
    st.markdown("### Historical Price (OHLC candlestick)")
    if not df.empty:
        st.caption(f"Data through **{df['Date'].max():%Y-%m-%d}** ({'live' if is_live else 'frozen 2015-2025 corpus'})")
    if df.empty:
        st.warning("No data available.")
        return
    max_days = min(len(df), 1500)
    default_days = min(360, max_days)  # 360 is reachable from min=60 with step=30 (clears slider warning)
    window = st.slider("Days to show", 60, max_days, default_days, step=30)
    d = df.tail(window)
    fig = go.Figure(go.Candlestick(x=d["Date"], open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"], name="OHLC"))
    fig.update_layout(template="plotly_white", height=520, xaxis_rangeslider_visible=False, title=f"{symbol} price")
    st.plotly_chart(fig, width='stretch')


def module_indicators(symbol: str) -> None:
    df, _ = load_featured(symbol)
    st.markdown("### Technical Indicators")
    if df.empty:
        st.warning("No data available.")
        return
    d = df.tail(500)
    f1 = go.Figure()
    for col in ["Close", "SMA_20", "EMA_20", "BB_Upper", "BB_Lower"]:
        f1.add_trace(go.Scatter(x=d["Date"], y=d[col], name=col))
    f1.update_layout(template="plotly_white", title="Price, SMA/EMA & Bollinger Bands", height=380)
    st.plotly_chart(f1, width='stretch')
    col1, col2 = st.columns(2)
    with col1:
        f2 = go.Figure([go.Scatter(x=d["Date"], y=d["RSI_14"], name="RSI 14")])
        f2.add_hline(y=70, line_dash="dash", line_color="red"); f2.add_hline(y=30, line_dash="dash", line_color="green")
        f2.update_layout(template="plotly_white", title="RSI 14", yaxis_range=[0, 100], height=320)
        st.plotly_chart(f2, width='stretch')
    with col2:
        f3 = go.Figure()
        f3.add_trace(go.Scatter(x=d["Date"], y=d["MACD"], name="MACD"))
        f3.add_trace(go.Scatter(x=d["Date"], y=d["MACD_Signal"], name="Signal"))
        f3.add_trace(go.Bar(x=d["Date"], y=d["MACD_Hist"], name="Hist", opacity=0.4))
        f3.update_layout(template="plotly_white", title="MACD", height=320)
        st.plotly_chart(f3, width='stretch')


def module_news(symbol: str) -> None:
    st.markdown("### Financial News + FinBERT Sentiment")
    live = load_live_news(symbol)
    if not live.empty:
        st.caption(f"🟢 **Live** — {len(live)} current headlines (Yahoo Finance) through "
                   f"**{live['date'].max():%Y-%m-%d}**, scored with FinBERT. "
                   f"Run `python -m src.live_news` to refresh.")
        news = live
    else:
        news = load_news(symbol)
        if news.empty:
            st.warning("No scored news for this stock. Run `python -m src.live_news` for current headlines.")
            return
        st.caption(f"🔵 Archive — {len(news):,} historical headlines (Times of India, 2015-2023) scored with FinBERT. "
                   f"Run `python -m src.live_news` for current news.")
    recent = news.tail(15).iloc[::-1]
    for _, r in recent.iterrows():
        color = {"positive": "🟢", "neutral": "⚪", "negative": "🔴"}.get(r["sentiment_label"], "⚪")
        st.markdown(f"{color} **{r['date']:%Y-%m-%d}** · _{r['sentiment_label']}_ ({r['sentiment_score']:+.2f}) — {r['headline']}")


@st.cache_resource(show_spinner=False)
def get_ret_model(symbol: str, model_name: str):
    from tensorflow.keras.models import load_model
    from src.train_transformer import PositionalEncoding
    path = PATHS.models / f"{prefix_of(symbol)}_{model_name.lower()}_ret_model.keras"
    return load_model(path, custom_objects={"PositionalEncoding": PositionalEncoding}) if path.exists() else None


def predict_next_close_ret(symbol: str, model_name: str, df: pd.DataFrame):
    """Next-day return forecast from the returns-mode model -> (return, close)."""
    scalers_path = PATHS.models / f"{prefix_of(symbol)}_ret_scalers.joblib"
    model = get_ret_model(symbol, model_name)
    if model is None or not scalers_path.exists() or len(df) < LOOKBACK:
        return None
    sc = load_joblib(scalers_path)
    window = sc["x_scaler"].transform(df[sc["features"]].tail(LOOKBACK)).astype(np.float32)[np.newaxis, ...]
    r = float(sc["y_scaler"].inverse_transform(np.asarray(model.predict(window, verbose=0)).reshape(-1, 1))[0, 0])
    return r, float(df["Close"].iloc[-1]) * (1 + r)


def module_prediction(symbol: str) -> None:
    st.markdown("### Prediction — Next-Day Forecast  \n*Research estimate — not investment advice.*")
    model_name = st.selectbox("Model", BASE_MODELS, index=BASE_MODELS.index("GRU"), format_func=label_of)

    df, is_live = load_featured(symbol)
    if df.empty:
        st.warning("No data available.")
        return
    lv = load_live_news(symbol)
    if not lv.empty:
        s = lv["sentiment_score"].mean()
        tone = "🟢 Positive" if s > 0.05 else "🔴 Negative" if s < -0.05 else "⚪ Neutral"
        st.info(f"📰 **Current news sentiment:** {tone} ({s:+.2f}) from {len(lv)} headlines "
                f"through {lv['date'].max():%Y-%m-%d} — shown as market context.")
    st.caption(f"Forecasting the trading day after **{df['Date'].max():%Y-%m-%d}** "
               f"({'live data' if is_live else 'frozen corpus — use Refresh to today'}).")

    res = predict_next_close_ret(symbol, model_name, df)
    if res is None:
        st.info(f"No returns-mode {label_of(model_name)} model for {symbol}. Run `python -m src.returns_predictions`.")
        return
    r, pred_close = res
    last_close = float(df["Close"].iloc[-1])
    test = load_returns_predictions(symbol)
    stats = accuracy_table(test).set_index("Model").loc[model_name] if not test.empty else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last Close", f"₹{last_close:,.2f}")
    c2.metric("Predicted Close", f"₹{pred_close:,.2f}", f"{pred_close - last_close:+,.2f} ({100 * r:+.2f}%)")
    c3.metric("Predicted direction", "▲ Up" if r > 0 else "▼ Down")
    if stats is not None:
        c4.metric("Test direction accuracy", f"{stats['Direction accuracy %']:.1f}%")
        lo, hi = pred_close - stats["RMSE ₹"], pred_close + stats["RMSE ₹"]
        st.caption(f"**Expected range:** ₹{lo:,.0f} – ₹{hi:,.0f} (± the model's held-out RMSE of ₹{stats['RMSE ₹']:,.0f}). "
                   "Next-day moves are close to a coin flip, so treat the point value as indicative.")

    hist = df.tail(60)
    next_label = "Next day"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Close"], name="Close (last 60 days)", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=[hist["Date"].iloc[-1], hist["Date"].iloc[-1] + pd.offsets.BDay(1)], y=[last_close, pred_close],
                             name=f"{next_label} forecast", mode="lines+markers", line=dict(color="#ff7f0e", dash="dash")))
    fig.update_layout(template="plotly_white", height=380, title=f"{symbol} — next-day Close forecast ({label_of(model_name)})",
                      yaxis_title="Close (₹)", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width='stretch')




@st.cache_data(show_spinner=False)
def load_returns_predictions(symbol: str) -> pd.DataFrame:
    """Held-out predictions of the returns-mode models (src/returns_predictions.py)."""
    path = PATHS.data_processed / f"{prefix_of(symbol)}_returns_test_predictions.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def accuracy_table(d: pd.DataFrame) -> pd.DataFrame:
    """All metrics on the held-out test period, computed from the saved predictions."""
    actual, r_actual = d["Actual_Close"], d["Actual_Return"]

    def row(name, pred_close, r_pred):
        err = pred_close - actual
        mape = float((err.abs() / actual).mean() * 100)
        rec = {
            "Model": name,
            # Return-level skill: where the models actually differ.
            "Direction accuracy %": np.nan,
            "Days predicted up %": np.nan,
            "Return correlation": np.nan,
            "Avg predicted move %": np.nan,
            # Price-level fit: dominated by today's price, so close to the random walk.
            "Price accuracy %": 100 - mape,
            "RMSE ₹": float(np.sqrt((err ** 2).mean())),
            "R²": float(1 - (err ** 2).sum() / ((actual - actual.mean()) ** 2).sum()),
        }
        if r_pred is not None:
            rec["Direction accuracy %"] = float((np.sign(r_pred) == np.sign(r_actual)).mean() * 100)
            rec["Days predicted up %"] = float((r_pred > 0).mean() * 100)
            rec["Avg predicted move %"] = float(r_pred.abs().mean() * 100)
            if r_pred.std() > 0:
                rec["Return correlation"] = float(np.corrcoef(r_pred, r_actual)[0, 1])
        return rec

    rows = [row(m, d[f"{m}_Close"], d[f"{m}_Return"]) for m in BASE_MODELS if f"{m}_Close" in d]
    rows.append(row("Random walk (baseline)", d["Naive_Close"], None))
    always_up = row("Always up (baseline)", d["Naive_Close"], pd.Series(1.0, index=d.index))
    always_up.update({k: np.nan for k in ["Price accuracy %", "RMSE ₹", "R²", "Avg predicted move %"]})
    rows.append(always_up)
    actual_row = {"Model": "Actual market (reference)", "Avg predicted move %": float(r_actual.abs().mean() * 100)}
    rows.append(actual_row)
    return pd.DataFrame(rows)


def format_table(df: pd.DataFrame, fmt: dict[str, str]) -> pd.DataFrame:
    """Render numbers as text with "—" for not-applicable cells."""
    out = df.copy()
    for col, f in fmt.items():
        if col in out:
            out[col] = out[col].map(lambda v: "—" if pd.isna(v) else f.format(v))
    return out


ACC_FORMAT = {"Direction accuracy %": "{:.1f}", "Days predicted up %": "{:.0f}", "Return correlation": "{:+.3f}",
              "Avg predicted move %": "{:.3f}", "Price accuracy %": "{:.2f}", "RMSE ₹": "{:.2f}", "R²": "{:.3f}"}

WHY_SIMILAR = (
    "**Why the price metrics are almost identical across models.** Real daily moves average about 1% per day, "
    "but every model predicts much smaller moves (see *Avg predicted move %*). Next-day returns are mostly noise, "
    "so a model trained to minimise squared error learns to stay close to zero — the safest guess. The predicted "
    "price is therefore within a few rupees of today's price, and price accuracy / RMSE / R² match the random walk. "
    "The models do differ in the **direction** and **size** of the move they predict, which is what the "
    "direction-accuracy and return-correlation columns measure.")


def module_actual_vs_pred(symbol: str) -> None:
    st.markdown("### Actual vs Predicted (held-out test set, Close)")
    d = load_returns_predictions(symbol)
    if d.empty:
        st.info("No test predictions yet. Run `python -m src.returns_predictions`.")
        return
    model_name = st.selectbox("Model", BASE_MODELS, index=BASE_MODELS.index("GRU"), format_func=label_of, key="avp")
    st.caption(f"Test period **{d['Date'].min():%Y-%m-%d} → {d['Date'].max():%Y-%m-%d}** ({len(d)} trading days), "
               "never seen during training. Each model predicts the next-day **return** from the previous 60 days; "
               "price = today's Close × (1 + predicted return).")

    tbl = accuracy_table(d).set_index("Model")
    m = tbl.loc[model_name]
    rw = tbl.loc["Random walk (baseline)"]
    up = tbl.loc["Always up (baseline)"]
    edge = m["Direction accuracy %"] - up["Direction accuracy %"]
    corr = m["Return correlation"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Direction accuracy", f"{m['Direction accuracy %']:.1f}%",
              f"{edge:+.1f} pts vs always-up" if abs(edge) >= 0.05 else "same as always-up",
              delta_color="normal" if abs(edge) >= 0.05 else "off")
    c2.metric("Return correlation", "—" if pd.isna(corr) else f"{corr:+.3f}",
              help="Correlation between predicted and actual next-day return (0 = no signal)")
    c3.metric("Predicted up-days", f"{m['Days predicted up %']:.0f}%")
    c4.metric("Price accuracy", f"{m['Price accuracy %']:.2f}%", help="100 − MAPE; the random walk scores the same")

    window = st.slider("Days to show", 30, len(d), len(d), step=10, key="avp_days")
    v = d.tail(window)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=v["Date"], y=v["Actual_Close"], name="Actual", line=dict(color="#1f77b4", width=2)))
    fig.add_trace(go.Scatter(x=v["Date"], y=v[f"{model_name}_Close"], name=f"Predicted ({label_of(model_name)})",
                             line=dict(color="#ff7f0e", width=1.6)))
    if st.checkbox("Show random-walk baseline (tomorrow = today)", value=False, key="avp_rw"):
        fig.add_trace(go.Scatter(x=v["Date"], y=v["Naive_Close"], name="Random walk", line=dict(color="#7f7f7f", dash="dot")))
    fig.update_layout(template="plotly_white", height=480, title=f"{symbol} — Actual vs Predicted Close ({label_of(model_name)})",
                      yaxis_title="Close (₹)", legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width='stretch')
    st.caption(f"Random-walk baseline on the same days: price accuracy {rw['Price accuracy %']:.2f}%, R² {rw['R²']:.3f}. "
               "Next-day price is dominated by today's price, so every model's price line tracks the actual closely.")

    st.markdown("#### Predicted vs actual daily return — where the models differ")
    from plotly.subplots import make_subplots
    rfig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.45, 0.55],
                         subplot_titles=("Actual next-day return (%)", "Predicted next-day return (%) — note the much smaller scale"))
    up_mask = v["Actual_Return"] >= 0
    rfig.add_trace(go.Bar(x=v["Date"], y=v["Actual_Return"] * 100, name="Actual return",
                          marker_color=np.where(up_mask, "#2ca02c", "#d62728")), row=1, col=1)
    palette = {"LSTM": "#1f77b4", "GRU": "#ff7f0e", "Transformer": "#9467bd", "Hybrid": "#17becf"}
    for name in BASE_MODELS:
        if f"{name}_Return" in v:
            selected = name == model_name
            rfig.add_trace(go.Scatter(x=v["Date"], y=v[f"{name}_Return"] * 100, name=f"{label_of(name)} predicted",
                                      line=dict(color=palette[name], width=2.6 if selected else 1.2),
                                      opacity=1.0 if selected else 0.6), row=2, col=1)
    rfig.add_hline(y=0, line_dash="dot", line_color="#7f7f7f", row=2, col=1)
    rfig.update_layout(template="plotly_white", height=560, showlegend=True,
                       legend=dict(orientation="h", y=-0.08), margin=dict(t=60))
    st.plotly_chart(rfig, width='stretch')
    st.caption(f"Actual moves average {d['Actual_Return'].abs().mean() * 100:.2f}% per day; "
               f"{label_of(model_name)} predicts {d[f'{model_name}_Return'].abs().mean() * 100:.3f}% on average. "
               "Above the dotted zero line = model expects a rise; below = a fall.")
    st.info(WHY_SIMILAR)

    with st.expander("Earlier price-level models (why we moved to returns)"):
        fig_path = PATHS.figures / f"{prefix_of(symbol)}_{model_name}_Close_actual_vs_predicted.png"
        st.markdown("The first version predicted the raw price. The test-period prices are **above the training range**, "
                    "and a train-fit MinMax scaler cannot extrapolate, so some models collapsed to a flat line. "
                    "Predicting returns removes this problem; this chart is kept for transparency.")
        if fig_path.exists():
            st.image(str(fig_path), width='stretch')


def _close_metrics_table(symbol: str) -> pd.DataFrame:
    report = load_eval_report(symbol)
    hf = load_hybrid_finbert_report(symbol)
    rows = []
    for m in BASE_MODELS:
        if m in report and "Close" in report[m]:
            rows.append({"Model": m, **{k: report[m]["Close"][k] for k in ["RMSE", "MAE", "MAPE", "R2"]}})
    if "hybrid_finbert" in hf:
        rows.append({"Model": "Hybrid + FinBERT", **{k: hf["hybrid_finbert"]["Close"][k] for k in ["RMSE", "MAE", "MAPE", "R2"]}})
    return pd.DataFrame(rows)


def module_comparison(symbol: str) -> None:
    st.markdown("### Model Comparison — accuracy on the held-out test set")
    d = load_returns_predictions(symbol)
    if not d.empty:
        tbl = accuracy_table(d)
        st.dataframe(format_table(tbl, ACC_FORMAT), width='stretch', hide_index=True)
        st.markdown(
            "**How to read this.** The honest measure of skill is **direction accuracy** (did the model call up/down "
            "correctly?) compared with the *always-up* baseline, plus the **return correlation** (0 = no signal). "
            "Next-day direction of large, liquid stocks is close to a coin flip (weak-form market efficiency), so "
            "50–55% is realistic; published 80–90%+ next-day figures usually come from data leakage.")
        st.info(WHY_SIMILAR)

        for metric, fmt in [("Direction accuracy %", "{:.1f}"), ("Return correlation", "{:+.3f}")]:
            st.markdown(f"#### All five stocks — {metric.replace(' %', ' (%)').lower()}")
            rows = []
            for s in SYMBOLS:
                ds = load_returns_predictions(s)
                if ds.empty:
                    continue
                t = accuracy_table(ds).set_index("Model")[metric]
                rec = {"Stock": s, **{m: t.get(m) for m in BASE_MODELS}}
                if metric == "Direction accuracy %":
                    rec["Always up"] = t.get("Always up (baseline)")
                rows.append(rec)
            if rows:
                all_df = pd.DataFrame(rows)
                avg = {"Stock": "Average", **{c: all_df[c].mean() for c in all_df.columns if c != "Stock"}}
                all_df = pd.concat([all_df, pd.DataFrame([avg])], ignore_index=True)
                st.dataframe(format_table(all_df, {c: fmt for c in all_df.columns if c != "Stock"}), width='stretch', hide_index=True)

    with st.expander("Earlier price-level models (first version, kept for transparency)"):
        _price_level_comparison(symbol)


def _price_level_comparison(symbol: str) -> None:
    table = _close_metrics_table(symbol)
    if table.empty:
        st.info("No evaluation reports yet. Train the models first.")
        return
    table = table.sort_values("RMSE")
    st.dataframe(table.style.format({"RMSE": "{:.2f}", "MAE": "{:.2f}", "MAPE": "{:.2f}", "R2": "{:.3f}"}), width='stretch', hide_index=True)
    fig = px.bar(table, x="Model", y=["RMSE", "MAE", "MAPE"], barmode="group", template="plotly_white", title="Forecasting error by model")
    st.plotly_chart(fig, width='stretch')

    # Reality check: the random-walk baseline + directional accuracy (honest benchmark).
    naive_path = PATHS.tables / "naive_comparison.csv"
    if naive_path.exists():
        st.markdown("#### Reality check — vs. random walk (predict *tomorrow = today*)")
        nc = pd.read_csv(naive_path)
        nc = nc[nc["Stock"] == symbol][["Model", "RMSE", "R2", "DirAcc", "Beats_naive"]]
        if not nc.empty:
            st.dataframe(nc.style.format({"RMSE": "{:.2f}", "R2": "{:.3f}", "DirAcc": "{:.1f}"}), width='stretch', hide_index=True)
            st.caption("On price *levels*, R² is inflated (the random walk itself scores ~0.98) and **no model beats it**. "
                       "Directional accuracy (% of up/down calls correct) is the honest metric — it sits near 50%, i.e. close to chance. "
                       "This is the well-known efficient-market/random-walk result, reported openly rather than hidden.")


def module_news_impact(symbol: str) -> None:
    st.markdown("### News Impact")
    news = load_news(symbol)
    if news.empty:
        st.warning("No scored news for this stock.")
        return
    counts = news["sentiment_label"].value_counts()
    col1, col2 = st.columns(2)
    with col1:
        pie = px.pie(values=counts.values, names=counts.index, title="Sentiment distribution",
                     color=counts.index, color_discrete_map={"positive": "#2ca02c", "neutral": "#9e9e9e", "negative": "#d62728"})
        st.plotly_chart(pie, width='stretch')
    with col2:
        # Drop months with no news so the line doesn't break into gaps; show markers
        # so sparse-coverage stocks (e.g. ICICIBANK) still render clearly.
        monthly = news.set_index("date")["sentiment_score"].resample("ME").mean().dropna().reset_index()
        line = px.line(monthly, x="date", y="sentiment_score", title="Monthly mean sentiment (months with news)",
                       template="plotly_white", markers=True)
        line.update_traces(connectgaps=True)
        line.add_hline(y=0, line_dash="dash")
        st.plotly_chart(line, width='stretch')
    # Ablation: does news help? (if available)
    abl_path = PATHS.tables / "ablation_study_average.csv"
    if abl_path.exists():
        st.markdown("#### Ablation — does news sentiment help? (avg across stocks)")
        st.dataframe(pd.read_csv(abl_path), width='stretch')

    # Complete 2x4 ablation: every model, with vs without news (this stock).
    ablation2x4 = PATHS.tables / "news_ablation_2x4.csv"
    if ablation2x4.exists():
        st.markdown("#### Every model — with vs without news (Close RMSE, this stock)")
        df2 = pd.read_csv(ablation2x4)
        df2 = df2[df2["Stock"] == symbol][["Model", "RMSE_no_news", "RMSE_with_news", "RMSE_delta", "news_helps"]]
        if not df2.empty:
            st.dataframe(df2.style.format({"RMSE_no_news": "{:.2f}", "RMSE_with_news": "{:.2f}", "RMSE_delta": "{:+.2f}"}), width='stretch', hide_index=True)
            st.caption("Negative RMSE_delta = news improved that model. Across all stocks the effect is small and mixed — "
                       "consistent with our finding that news sentiment adds little to next-day accuracy.")


# ----------------------------- Layout ------------------------------------

st.sidebar.title("Hybrid LSTM-Transformer + FinBERT")
st.sidebar.caption("Next-day stock forecasting · research dashboard")
symbol = st.sidebar.selectbox("Stock", SYMBOLS, index=0)
page = st.sidebar.radio("Module", [
    "Overview", "Historical Price", "Technical Indicators", "Financial News",
    "Prediction", "Actual vs Predicted", "Model Comparison", "News Impact",
])
st.sidebar.markdown("---")
_live_path = PATHS.data_market / f"{prefix_of(symbol)}_latest_featured.csv"
if _live_path.exists():
    from datetime import datetime as _dt
    st.sidebar.caption(f"🟢 Live data refreshed: {_dt.fromtimestamp(_live_path.stat().st_mtime):%Y-%m-%d %H:%M}")
else:
    st.sidebar.caption("🔵 Using frozen 2015-2025 corpus")
if st.sidebar.button("🔄 Refresh to today", width='stretch'):
    from src.refresh_live import refresh_all
    with st.spinner("Downloading latest market data from Yahoo Finance…"):
        try:
            refresh_all()
            st.cache_data.clear()
            st.sidebar.success("Refreshed to today.")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(f"Refresh failed: {exc}")

st.sidebar.markdown("---")
st.sidebar.caption(
    "Training data: Yahoo Finance 2015–2025 (frozen for reproducibility); the dashboard refreshes live prices to today. "
    "News: Times of India archive (historical) + Yahoo Finance (live), scored with FinBERT. "
    "Research & education only — not investment advice."
)

st.title("Hybrid LSTM-Transformer Stock Price Forecasting")

{
    "Overview": module_overview,
    "Historical Price": module_historical,
    "Technical Indicators": module_indicators,
    "Financial News": module_news,
    "Prediction": module_prediction,
    "Actual vs Predicted": module_actual_vs_pred,
    "Model Comparison": module_comparison,
    "News Impact": module_news_impact,
}[page](symbol)
