from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .sequence_generator import split_sequences_by_index
from .utils import ensure_directories, get_paths, save_dataframe, save_joblib, save_json, setup_logging, slugify_symbol, train_val_split_time_series

logger = setup_logging(__name__)


@dataclass
class PreprocessingArtifacts:
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: MinMaxScaler
    feature_columns: list[str]
    close_index: int
    split_index: int
    lookback: int
    artifact_prefix: str
    target_columns: list[str]
    target_indices: list[int]


DEFAULT_FEATURE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "SMA_20",
    "EMA_20",
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Hist",
    "BB_Upper",
    "BB_Middle",
    "BB_Lower",
    "ATR",
]


def prepare_dataset(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
    lookback: int = 60,
    train_ratio: float = 0.8,
    symbol: str = "reliance_ns",
    scaler_name: str = "stock_scaler.joblib",
    target_columns: Sequence[str] | None = None,
) -> PreprocessingArtifacts:
    if "Close" not in df.columns:
        raise ValueError("Close column is required for forecasting")

    features = list(feature_columns or DEFAULT_FEATURE_COLUMNS)
    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    targets = list(target_columns or ["Close"])
    missing_targets = [column for column in targets if column not in features]
    if missing_targets:
        raise ValueError(f"Target columns must be part of the feature set: {missing_targets}")
    target_indices = [features.index(column) for column in targets]

    working = df.copy().sort_values("Date").reset_index(drop=True)
    working = working.replace([np.inf, -np.inf], np.nan)
    working = working.ffill().bfill()
    working = working.dropna(subset=features)
    train_frame, _ = train_val_split_time_series(working, split_ratio=train_ratio)
    split_index = len(train_frame)

    scaler = MinMaxScaler()
    scaled_frame = working[features].copy()
    scaler.fit(train_frame[features])
    scaled_values = scaler.transform(scaled_frame)

    close_index = features.index("Close")
    target_arg = target_indices[0] if len(target_indices) == 1 else target_indices
    x_train, x_test, y_train, y_test = split_sequences_by_index(
        scaled_values, split_index=split_index, lookback=lookback, target_index=target_arg
    )

    paths = ensure_directories(get_paths())
    prefix = slugify_symbol(symbol)
    save_joblib(scaler, paths.models / f"{prefix}_{scaler_name}")
    save_json(
        {
            "feature_columns": features,
            "close_index": features.index("Close"),
            "target_columns": targets,
            "target_indices": target_indices,
            "lookback": lookback,
            "train_ratio": train_ratio,
            "split_index": split_index,
            "sequence_shape": [int(x_train.shape[1]), int(x_train.shape[2])],
        },
        paths.results / "preprocessing_metadata.json",
    )
    save_dataframe(working, paths.data_processed / f"{prefix}_prepared_dataset.csv")
    logger.info("Prepared dataset with %s training sequences and %s test sequences", len(x_train), len(x_test))
    return PreprocessingArtifacts(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        scaler=scaler,
        feature_columns=features,
        close_index=features.index("Close"),
        split_index=split_index,
        lookback=lookback,
        artifact_prefix=prefix,
        target_columns=targets,
        target_indices=target_indices,
    )
