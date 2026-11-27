# Workflow Diagram

```mermaid
flowchart TD
    S[Start] --> A[Select Stock Symbol]
    A --> B[Download Historical Data]
    B --> C[Clean and Validate]
    C --> D[Add Technical Indicators]
    D --> E[Scale Features]
    E --> F[Create 60-Day Sequences]
    F --> G[Train Models]
    G --> H[Evaluate Predictions]
    H --> I[Compare Metrics]
    I --> J[Open Streamlit Dashboard]
    J --> K[View Analysis and Forecasts]
```

## Operational Flow

1. The user selects a stock and period.
2. Historical data is downloaded from Yahoo Finance.
3. Technical indicators are computed and saved.
4. The dataset is scaled and transformed into supervised sequences.
5. LSTM, GRU, Transformer, and Hybrid models are trained.
6. Metrics and charts are generated for comparison.
7. The dashboard presents analysis and prediction outputs interactively.
