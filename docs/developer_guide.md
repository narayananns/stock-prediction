# Developer Guide

## Module Overview

- `src/data_collection.py`: Yahoo Finance download, validation, and raw-data persistence
- `src/feature_engineering.py`: technical indicators and feature reports
- `src/preprocessing.py`: scaling, split logic, and sequence generation
- `src/sequence_generator.py`: reusable sliding-window creation
- `src/train_lstm.py`: LSTM training pipeline
- `src/train_gru.py`: GRU training pipeline
- `src/train_transformer.py`: Transformer training pipeline
- `src/train_hybrid.py`: Hybrid LSTM + Transformer pipeline
- `src/evaluation.py`: metrics and comparison plots
- `src/inference.py`: model loading and next-day prediction helpers
- `app/streamlit_app.py`: user-facing dashboard

## Coding Conventions

- Keep functions small and testable.
- Prefer type hints and explicit return types.
- Use symbol-specific artifact names when saving outputs.
- Save charts and reports under `results/`.

## Typical Development Loop

1. Update the feature engineering or model logic.
2. Run `python main.py --symbol RELIANCE.NS --period 10y`.
3. Inspect generated outputs under `results/`.
4. Open the dashboard and verify the charts.

## Reproducibility Notes

- Seed values are centralized in `src/utils.py`.
- Chronological splits are used to avoid leakage.
- Scalers are fit only on the training segment.
