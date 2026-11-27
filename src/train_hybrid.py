from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Add, Dense, Dropout, GlobalAveragePooling1D, GRU, LSTM, LayerNormalization, MultiHeadAttention

from .data_collection import collect_and_save
from .feature_engineering import add_technical_indicators
from .model_utils import save_model_summary, train_and_save_model
from .preprocessing import PreprocessingArtifacts, prepare_dataset
from .train_transformer import PositionalEncoding, transformer_encoder
from .utils import load_dataframe


def build_hybrid_model(input_shape: tuple[int, int], n_outputs: int = 1) -> Model:
    sequence_length, feature_count = input_shape
    inputs = Input(shape=input_shape)
    x = LSTM(64, return_sequences=True)(inputs)
    x = Dropout(0.2)(x)
    x = Dense(64)(x)
    x = PositionalEncoding(sequence_length, 64)(x)
    x = transformer_encoder(x, head_size=32, num_heads=4, ff_dim=128, dropout=0.2)
    x = GlobalAveragePooling1D()(x)
    x = Dense(32, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(n_outputs)(x)
    return Model(inputs, outputs, name="hybrid_lstm_transformer_model")


def train_hybrid(artifacts: PreprocessingArtifacts, epochs: int = 60, batch_size: int = 32) -> dict[str, list[float]]:
    model = build_hybrid_model((artifacts.x_train.shape[1], artifacts.x_train.shape[2]), n_outputs=len(artifacts.target_columns))
    save_model_summary(model, f"{artifacts.artifact_prefix}_hybrid_model_summary.txt")
    return train_and_save_model(
        model,
        artifacts.x_train,
        artifacts.y_train,
        artifacts.x_test,
        artifacts.y_test,
        model_name=f"{artifacts.artifact_prefix}_hybrid_model",
        epochs=epochs,
        batch_size=batch_size,
    )


def run_default_pipeline(symbol: str = "RELIANCE.NS") -> dict[str, list[float]]:
    raw_path = collect_and_save(symbol)
    raw_df = load_dataframe(raw_path)
    featured = add_technical_indicators(raw_df)
    artifacts = prepare_dataset(featured, symbol=symbol)
    return train_hybrid(artifacts)


if __name__ == "__main__":
    run_default_pipeline()
