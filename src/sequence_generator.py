from __future__ import annotations

from typing import Sequence

import numpy as np


def create_sequences(
    data: np.ndarray,
    lookback: int = 60,
    target_index: int | Sequence[int] = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Create rolling windows for supervised time-series learning.

    Each window covers rows ``[index-lookback, index)`` and the target is the
    value(s) of column(s) ``target_index`` at the next step ``index`` — i.e.
    next-day prediction. ``target_index`` may be a single column (returns 1D
    targets) or a sequence of columns for multi-output OHLC (returns 2D targets).
    It must point at the scaled target price columns (spec §4).
    """
    if data.ndim != 2:
        raise ValueError("Expected a 2D array shaped as (timesteps, features)")
    if len(data) <= lookback:
        raise ValueError("Not enough rows to build sequences for the requested lookback")

    multi = not isinstance(target_index, int)
    cols = list(target_index) if multi else [target_index]

    features, targets = [], []
    for index in range(lookback, len(data)):
        features.append(data[index - lookback : index])
        targets.append(data[index, cols])
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(targets, dtype=np.float32)
    if not multi:
        y = y.reshape(-1)  # keep single-target output 1D for backward compatibility
    return x, y


def split_sequences_by_index(
    data: np.ndarray,
    split_index: int,
    lookback: int = 60,
    target_index: int | Sequence[int] = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build train/test sequences while preserving chronological order."""
    train_frame = data[:split_index]
    test_frame = data[max(0, split_index - lookback) :]
    x_train, y_train = create_sequences(train_frame, lookback=lookback, target_index=target_index)
    x_test, y_test = create_sequences(test_frame, lookback=lookback, target_index=target_index)
    return x_train, x_test, y_train, y_test
