from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_raw: Path
    data_processed: Path
    data_market: Path
    data_news: Path
    notebooks: Path
    src: Path
    models: Path
    results: Path
    figures: Path
    metrics: Path
    predictions: Path
    tables: Path
    docs: Path
    paper: Path
    app: Path


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def get_paths(root: Path | None = None) -> ProjectPaths:
    root_path = root or get_project_root()
    return ProjectPaths(
        root=root_path,
        data_raw=root_path / "data" / "raw",
        data_processed=root_path / "data" / "processed",
        data_market=root_path / "data" / "market",
        data_news=root_path / "data" / "news",
        notebooks=root_path / "notebooks",
        src=root_path / "src",
        models=root_path / "models",
        results=root_path / "results",
        figures=root_path / "results" / "figures",
        metrics=root_path / "results" / "metrics",
        predictions=root_path / "results" / "predictions",
        tables=root_path / "results" / "tables",
        docs=root_path / "docs",
        paper=root_path / "paper",
        app=root_path / "app",
    )


def slugify_symbol(symbol: str) -> str:
    return symbol.replace(".", "_").replace("-", "_").lower()


def ensure_directories(paths: ProjectPaths | None = None) -> ProjectPaths:
    project_paths = paths or get_paths()
    for path in project_paths.__dict__.values():
        path.mkdir(parents=True, exist_ok=True)
    return project_paths


def setup_logging(name: str = "stock_prediction", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:
        pass


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True if isinstance(df.index, pd.DatetimeIndex) else False)


def load_dataframe(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.sort_values("Date")
    return df


def save_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_joblib(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_joblib(path: Path) -> Any:
    return joblib.load(path)


def save_matplotlib_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def compute_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float]:
    y_true_array = np.asarray(list(y_true), dtype=float)
    y_pred_array = np.asarray(list(y_pred), dtype=float)
    mae = mean_absolute_error(y_true_array, y_pred_array)
    rmse = float(np.sqrt(mean_squared_error(y_true_array, y_pred_array)))
    denom = np.where(np.abs(y_true_array) < 1e-8, np.nan, y_true_array)
    mape = float(np.nanmean(np.abs((y_true_array - y_pred_array) / denom)) * 100)
    r2 = r2_score(y_true_array, y_pred_array)
    return {"MAE": float(mae), "RMSE": rmse, "MAPE": mape, "R2": float(r2)}


def inverse_transform_column(scaler: MinMaxScaler, values: Iterable[float], column_index: int, feature_count: int) -> np.ndarray:
    values_array = np.asarray(list(values), dtype=float).reshape(-1, 1)
    placeholder = np.zeros((len(values_array), feature_count), dtype=float)
    placeholder[:, column_index] = values_array[:, 0]
    inverse = scaler.inverse_transform(placeholder)
    return inverse[:, column_index]


def safe_date_sort(df: pd.DataFrame) -> pd.DataFrame:
    if "Date" in df.columns:
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df = df.dropna(subset=["Date"]).sort_values("Date")
    return df


def train_val_split_time_series(
    df: pd.DataFrame,
    split_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(df) * split_ratio)
    return df.iloc[:split_index].copy(), df.iloc[split_index:].copy()


def build_feature_summary(df: pd.DataFrame, target_column: str = "Close") -> dict[str, Any]:
    numeric_df = df.select_dtypes(include=[np.number])
    correlation = numeric_df.corr(numeric_only=True)
    target_corr = {}
    if target_column in correlation.columns:
        target_corr = correlation[target_column].sort_values(ascending=False).to_dict()
    return {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": numeric_df.describe().to_dict(),
        "target_correlation": target_corr,
    }
