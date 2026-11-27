from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from .feature_engineering import add_technical_indicators
from .preprocessing import DEFAULT_FEATURE_COLUMNS
from .train_transformer import PositionalEncoding
from .utils import ensure_directories, get_paths, inverse_transform_column, load_joblib, setup_logging, slugify_symbol

logger = setup_logging(__name__)


MODEL_FILES = {
    "LSTM": "lstm_model.keras",
    "GRU": "gru_model.keras",
    "Transformer": "transformer_model.keras",
    "Hybrid": "hybrid_model.keras",
    # News-fused variants (trained on the 19-feature fused matrix).
    "lstm_finbert": "lstm_finbert_model.keras",
    "gru_finbert": "gru_finbert_model.keras",
    "transformer_finbert": "transformer_finbert_model.keras",
    "hybrid_finbert": "hybrid_finbert_model.keras",
}


def model_path_for(symbol: str, model_name: str) -> Path:
    paths = ensure_directories(get_paths())
    prefix = slugify_symbol(symbol)
    return paths.models / f"{prefix}_{MODEL_FILES[model_name]}"


def scaler_path_for(symbol: str) -> Path:
    paths = ensure_directories(get_paths())
    prefix = slugify_symbol(symbol)
    return paths.models / f"{prefix}_stock_scaler.joblib"

def load_symbol_scaler(symbol: str):
    scaler_path = scaler_path_for(symbol)
    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
    return load_joblib(scaler_path)


def load_forecasting_model(symbol: str, model_name: str):
    model_path = model_path_for(symbol, model_name)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return load_model(model_path, custom_objects={"PositionalEncoding": PositionalEncoding})


def latest_feature_window(df: pd.DataFrame, lookback: int, scaler, feature_columns: Iterable[str] | None = None) -> np.ndarray:
    features = list(feature_columns or DEFAULT_FEATURE_COLUMNS)
    featured = add_technical_indicators(df)
    if len(featured) < lookback:
        raise ValueError("Not enough rows to create the latest forecasting window")
    latest = featured[features].tail(lookback)
    scaled = scaler.transform(latest)
    return scaled[np.newaxis, ...]


def predict_next_close(
    symbol: str,
    model_name: str,
    df: pd.DataFrame,
    lookback: int,
    scaler=None,
    feature_columns: Iterable[str] | None = None,
) -> float:
    scaler = scaler or load_symbol_scaler(symbol)
    model = load_forecasting_model(symbol, model_name)
    window = latest_feature_window(df, lookback=lookback, scaler=scaler, feature_columns=feature_columns)
    prediction_scaled = model.predict(window, verbose=0).reshape(-1)
    close_index = list(feature_columns or DEFAULT_FEATURE_COLUMNS).index("Close")
    prediction = inverse_transform_column(scaler, prediction_scaled, close_index, window.shape[-1])
    return float(prediction[0])
