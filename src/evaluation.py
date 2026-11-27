from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import compute_metrics, ensure_directories, get_paths, inverse_transform_column, load_joblib, save_dataframe, save_json, save_matplotlib_figure, setup_logging

logger = setup_logging(__name__)


def evaluate_multioutput(model, artifacts, plot_prefix: str | None = None) -> dict[str, dict[str, float]]:
    """Evaluate a (possibly multi-output) model per target column in price units.

    Returns ``{target_column: {MAE, RMSE, MAPE, R2}}``. Predictions and targets
    are inverse-transformed back to rupee prices using each column's scaler
    position before metrics are computed. Also plots actual-vs-predicted per target.
    """
    preds = np.asarray(model.predict(artifacts.x_test, verbose=0))
    y_true = np.asarray(artifacts.y_test)
    n_targets = len(artifacts.target_columns)
    preds = preds.reshape(len(preds), n_targets)
    y_true = y_true.reshape(len(y_true), n_targets)
    n_features = len(artifacts.feature_columns)

    results: dict[str, dict[str, float]] = {}
    for j, column in enumerate(artifacts.target_columns):
        col_index = artifacts.feature_columns.index(column)
        actual = inverse_transform_column(artifacts.scaler, y_true[:, j], col_index, n_features)
        predicted = inverse_transform_column(artifacts.scaler, preds[:, j], col_index, n_features)
        results[column] = compute_metrics(actual, predicted)
        if plot_prefix:
            plot_actual_vs_predicted(actual, predicted, f"{plot_prefix}_{column}", prefix=artifacts.artifact_prefix)
    return results


def evaluate_model_predictions(
    y_true_scaled,
    y_pred_scaled,
    scaler,
    feature_count: int,
    close_index: int = 3,
) -> dict[str, float]:
    y_true = inverse_transform_column(scaler, y_true_scaled, close_index, feature_count)
    y_pred = inverse_transform_column(scaler, y_pred_scaled, close_index, feature_count)
    return compute_metrics(y_true, y_pred)


def build_comparison_table(results: Mapping[str, Mapping[str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(results).T
    frame = frame[["MAE", "RMSE", "MAPE", "R2"]]
    frame = frame.sort_values("RMSE")
    return frame


def save_comparison_artifacts(comparison_df: pd.DataFrame, prefix: str | None = None) -> tuple[Path, Path]:
    paths = ensure_directories(get_paths())
    prefix_text = f"{prefix}_" if prefix else ""
    csv_path = paths.results / f"{prefix_text}model_comparison.csv"
    png_path = paths.figures / f"{prefix_text}model_comparison_chart.png"
    comparison_df.to_csv(csv_path, index=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    comparison_df[["MAE", "RMSE", "MAPE"]].plot(kind="bar", ax=ax)
    ax.set_title("Model Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Error")
    ax.grid(True, axis="y", alpha=0.3)
    save_matplotlib_figure(fig, png_path)
    return csv_path, png_path


def save_evaluation_report(results: Mapping[str, Mapping[str, float]], prefix: str | None = None) -> Path:
    paths = ensure_directories(get_paths())
    prefix_text = f"{prefix}_" if prefix else ""
    report_path = paths.results / f"{prefix_text}evaluation_report.json"
    save_json(results, report_path)
    return report_path


def plot_actual_vs_predicted(y_true, y_pred, model_name: str, output_path: Path | None = None, prefix: str | None = None) -> Path:
    paths = ensure_directories(get_paths())
    prefix_text = f"{prefix}_" if prefix else ""
    output = output_path or (paths.figures / f"{prefix_text}{model_name}_actual_vs_predicted.png")
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(y_true, label="Actual", linewidth=2)
    ax.plot(y_pred, label="Predicted", linewidth=2)
    ax.set_title(f"Actual vs Predicted - {model_name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save_matplotlib_figure(fig, output)
    return output
