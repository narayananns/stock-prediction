# Project Architecture

## High-Level Architecture

```mermaid
flowchart LR
    A[Yahoo Finance / yfinance] --> B[Data Collection]
    B --> C[Cleaning and Validation]
    C --> D[Feature Engineering]
    D --> E[Scaling and Sequence Generation]
    E --> F1[LSTM]
    E --> F2[GRU]
    E --> F3[Transformer]
    E --> F4[Hybrid LSTM + Transformer]
    F1 --> G[Evaluation]
    F2 --> G
    F3 --> G
    F4 --> G
    G --> H[Results and Figures]
    H --> I[Streamlit Dashboard]
```

## Layered View

- Data layer: raw Yahoo Finance OHLCV data
- Feature layer: technical indicators and reports
- Modeling layer: four deep learning architectures
- Evaluation layer: comparative metrics and charts
- Presentation layer: Streamlit dashboard

## Design Principle

The project keeps data preparation, modeling, inference, and visualization separate so that each stage can be run independently in notebooks, Colab, or VS Code.
