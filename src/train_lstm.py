from __future__ import annotations

from pathlib import Path

import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM

from .data_collection import collect_and_save
from .feature_engineering import add_technical_indicators
from .preprocessing import PreprocessingArtifacts, prepare_dataset
from .utils import load_dataframe, setup_logging
from .model_utils import train_and_save_model, save_model_summary

logger = setup_logging(__name__)


def build_lstm_model(input_shape: tuple[int, int], n_outputs: int = 1) -> Sequential:
    model = Sequential(
        [
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(n_outputs),
        ]
    )
    return model


def train_lstm(artifacts: PreprocessingArtifacts, epochs: int = 60, batch_size: int = 32) -> dict[str, list[float]]:
    model = build_lstm_model((artifacts.x_train.shape[1], artifacts.x_train.shape[2]), n_outputs=len(artifacts.target_columns))
    save_model_summary(model, f"{artifacts.artifact_prefix}_lstm_model_summary.txt")
    return train_and_save_model(
        model,
        artifacts.x_train,
        artifacts.y_train,
        artifacts.x_test,
        artifacts.y_test,
        model_name=f"{artifacts.artifact_prefix}_lstm_model",
        epochs=epochs,
        batch_size=batch_size,
    )


def run_default_pipeline(symbol: str = "RELIANCE.NS") -> dict[str, list[float]]:
    raw_path = collect_and_save(symbol)
    raw_df = load_dataframe(raw_path)
    featured = add_technical_indicators(raw_df)
    artifacts = prepare_dataset(featured, symbol=symbol)
    return train_lstm(artifacts)


if __name__ == "__main__":
    run_default_pipeline()
