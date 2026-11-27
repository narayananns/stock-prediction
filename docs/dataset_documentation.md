# Dataset Documentation

## Source

- Yahoo Finance via `yfinance`

## Default Stock

- `RELIANCE.NS`

## Supported Stocks

- `TCS.NS`
- `INFY.NS`
- `HDFCBANK.NS`
- `ICICIBANK.NS`

## Period

- Last 10 years by default

## Required Columns

- Date
- Open
- High
- Low
- Close
- Volume

## Data Validation

The pipeline checks for:

- Missing values
- Duplicate dates
- Non-numeric OHLCV values
- Date ordering

## Saved Artifacts

- Raw data: `data/raw/`
- Processed data: `data/processed/`
- Data quality report: `results/`

## Feature Set

- OHLCV
- SMA 20
- EMA 20
- RSI 14
- MACD
- Bollinger Bands
- ATR

## Sequence Setup

- Lookback window: 60 trading days
- Prediction target: next-day close price
- Split ratio: 80/20 chronological split
