from __future__ import annotations

from pathlib import Path
from typing import Any

import json
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.models import Model

from .utils import ensure_directories, get_paths, save_json, setup_logging

logger = setup_logging(__name__)


def get_callbacks() -> list[Any]:
    return [
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", patience=6, factor=0.5, min_lr=1e-6),
    ]


def train_and_save_model(
    model: Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    model_name: str,
    epochs: int = 60,
    batch_size: int = 32,
) -> dict[str, list[float]]:
    paths = ensure_directories(get_paths())
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=get_callbacks(),
        verbose=1,
        shuffle=False,
    )
    model_path = paths.models / f"{model_name}.keras"
    model.save(model_path)
    history_path = paths.results / f"{model_name}_history.json"
    save_json(history.history, history_path)
    logger.info("Saved model to %s", model_path)
    return history.history


def save_model_summary(model: Model, file_name: str) -> Path:
    paths = ensure_directories(get_paths())
    summary_path = paths.results / file_name
    lines: list[str] = []
    model.summary(print_fn=lines.append)
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path
