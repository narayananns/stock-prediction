# Research Deliverables

## Literature Review

Recent time-series forecasting studies show that recurrent neural networks, attention-based models, and hybrid architectures often outperform classical methods when price history and engineered indicators are combined.

## Problem Statement

Stock prices are noisy, non-stationary, and influenced by delayed temporal dependencies. The task is to predict the next-day closing price using historical OHLCV data and technical indicators while improving forecasting robustness over single-architecture baselines.

## Objectives

- Build a reproducible forecasting pipeline.
- Compare LSTM, GRU, Transformer, and Hybrid architectures.
- Evaluate predictions with MAE, RMSE, MAPE, and R2.
- Provide an interactive dashboard for analysis and prediction.

## Methodology

1. Collect historical data from Yahoo Finance.
2. Clean and validate the raw dataset.
3. Generate technical indicators.
4. Scale features and create fixed-length sequences.
5. Train four deep learning models.
6. Compare performance using standard regression metrics.

## System Architecture

The system is organized into data ingestion, feature engineering, preprocessing, model training, evaluation, and visualization layers.

## Mathematical Formulations

- MAE: $\frac{1}{n}\sum |y_i-\hat{y}_i|$
- RMSE: $\sqrt{\frac{1}{n}\sum (y_i-\hat{y}_i)^2}$
- MAPE: $\frac{100}{n}\sum \left|\frac{y_i-\hat{y}_i}{y_i}\right|$
- R2: $1 - \frac{\sum (y_i-\hat{y}_i)^2}{\sum (y_i-\bar{y})^2}$

## Experimental Setup

- Python with TensorFlow/Keras
- 60-day lookback window
- 80/20 chronological split
- Yahoo Finance daily stock data over the last 10 years

## Results and Discussion

The hybrid LSTM-Transformer model is expected to capture both short-range sequential dynamics and longer-range dependencies, which often improves stability relative to single-backbone models.

## Conclusion

The project demonstrates a modular, reproducible approach to stock forecasting and provides a research-ready basis for IEEE-style experimentation.

## Future Scope

- Multi-step forecasting
- Multi-stock joint training
- Additional exogenous variables
- Walk-forward validation
- Hyperparameter optimization
