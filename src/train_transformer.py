from __future__ import annotations

import math

import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Add, Dense, Dropout, GlobalAveragePooling1D, Layer, LayerNormalization, MultiHeadAttention

from .data_collection import collect_and_save
from .feature_engineering import add_technical_indicators
from .model_utils import save_model_summary, train_and_save_model
from .preprocessing import PreprocessingArtifacts, prepare_dataset
from .utils import load_dataframe


class PositionalEncoding(Layer):
    def __init__(self, sequence_length: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.d_model = d_model
        self.positional_encoding = self._build_encoding(sequence_length, d_model)

    @staticmethod
    def _build_encoding(sequence_length: int, d_model: int) -> tf.Tensor:
        angle_rads = np_angle_rates(sequence_length, d_model)
        sines = tf.sin(angle_rads[:, 0::2])
        cosines = tf.cos(angle_rads[:, 1::2])
        encoding = tf.concat([sines, cosines], axis=-1)
        return tf.cast(encoding[tf.newaxis, ...], dtype=tf.float32)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return inputs + self.positional_encoding[:, : tf.shape(inputs)[1], :]


def np_angle_rates(sequence_length: int, d_model: int) -> tf.Tensor:
    positions = tf.cast(tf.range(sequence_length)[:, tf.newaxis], tf.float32)
    dimensions = tf.cast(tf.range(d_model)[tf.newaxis, :], tf.float32)
    angle_rates = 1 / tf.pow(10000.0, (2 * (dimensions // 2)) / tf.cast(d_model, tf.float32))
    return positions * angle_rates


def transformer_encoder(x: tf.Tensor, head_size: int, num_heads: int, ff_dim: int, dropout: float) -> tf.Tensor:
    attention_output = MultiHeadAttention(num_heads=num_heads, key_dim=head_size, dropout=dropout)(x, x)
    attention_output = Dropout(dropout)(attention_output)
    attention_output = Add()([x, attention_output])
    attention_output = LayerNormalization(epsilon=1e-6)(attention_output)

    feed_forward = Dense(ff_dim, activation="relu")(attention_output)
    feed_forward = Dropout(dropout)(feed_forward)
    feed_forward = Dense(x.shape[-1])(feed_forward)
    feed_forward = Add()([attention_output, feed_forward])
    return LayerNormalization(epsilon=1e-6)(feed_forward)


def build_transformer_model(input_shape: tuple[int, int], n_outputs: int = 1) -> Model:
    sequence_length, feature_count = input_shape
    inputs = Input(shape=input_shape)
    x = Dense(64)(inputs)
    x = PositionalEncoding(sequence_length, 64)(x)
    x = transformer_encoder(x, head_size=32, num_heads=4, ff_dim=128, dropout=0.2)
    x = transformer_encoder(x, head_size=32, num_heads=4, ff_dim=128, dropout=0.2)
    x = GlobalAveragePooling1D()(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.2)(x)
    outputs = Dense(n_outputs)(x)
    return Model(inputs, outputs, name="transformer_model")


def train_transformer(artifacts: PreprocessingArtifacts, epochs: int = 60, batch_size: int = 32) -> dict[str, list[float]]:
    model = build_transformer_model((artifacts.x_train.shape[1], artifacts.x_train.shape[2]), n_outputs=len(artifacts.target_columns))
    save_model_summary(model, f"{artifacts.artifact_prefix}_transformer_model_summary.txt")
    return train_and_save_model(
        model,
        artifacts.x_train,
        artifacts.y_train,
        artifacts.x_test,
        artifacts.y_test,
        model_name=f"{artifacts.artifact_prefix}_transformer_model",
        epochs=epochs,
        batch_size=batch_size,
    )


def run_default_pipeline(symbol: str = "RELIANCE.NS") -> dict[str, list[float]]:
    raw_path = collect_and_save(symbol)
    raw_df = load_dataframe(raw_path)
    featured = add_technical_indicators(raw_df)
    artifacts = prepare_dataset(featured, symbol=symbol)
    return train_transformer(artifacts)


if __name__ == "__main__":
    run_default_pipeline()
