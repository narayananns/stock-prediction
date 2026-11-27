# User Guide

## 1. Choose a Stock

Supported symbols:

- RELIANCE.NS
- TCS.NS
- INFY.NS
- HDFCBANK.NS
- ICICIBANK.NS

## 2. Download Data

Use the CLI or the Streamlit dashboard to download historical data from Yahoo Finance.

## 3. Train Models

Run the full pipeline to train all models and generate comparison outputs.

```bash
python main.py --symbol RELIANCE.NS --period 10y
```

## 4. View the Dashboard

Launch the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

Use the sidebar to switch between:

- Home
- Data Analysis
- Technical Indicators
- Prediction
- Model Comparison

## 5. Interpret Outputs

- Lower MAE and RMSE indicate better forecasts.
- Higher R2 indicates better explanatory power.
- Compare the hybrid model against the baselines.
