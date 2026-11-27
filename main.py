from __future__ import annotations

import argparse
from typing import Callable

import numpy as np

from src.data_collection import collect_and_save
from src.evaluation import build_comparison_table, plot_actual_vs_predicted, save_comparison_artifacts, save_evaluation_report
from src.feature_engineering import add_technical_indicators, create_feature_visualizations
from src.inference import load_forecasting_model
from src.preprocessing import prepare_dataset
from src.train_gru import train_gru
from src.train_hybrid import train_hybrid
from src.train_lstm import train_lstm
from src.train_transformer import train_transformer
from src.utils import ensure_directories, get_paths, inverse_transform_column, load_dataframe, save_json, setup_logging

logger = setup_logging(__name__)

MODEL_TRAINERS: dict[str, Callable] = {
    "LSTM": train_lstm,
    "GRU": train_gru,
    "Transformer": train_transformer,
    "Hybrid": train_hybrid,
}


def evaluate_trained_model(model_name: str, artifacts) -> dict[str, float]:
    model = load_forecasting_model(artifacts.artifact_prefix, model_name)
    predictions_scaled = model.predict(artifacts.x_test, verbose=0).reshape(-1)
    actual_scaled = artifacts.y_test.reshape(-1)
    actual = inverse_transform_column(artifacts.scaler, actual_scaled, artifacts.close_index, len(artifacts.feature_columns))
    predicted = inverse_transform_column(artifacts.scaler, predictions_scaled, artifacts.close_index, len(artifacts.feature_columns))
    metrics = {
        "MAE": float(np.mean(np.abs(actual - predicted))),
        "RMSE": float(np.sqrt(np.mean((actual - predicted) ** 2))),
        "MAPE": float(np.mean(np.abs((actual - predicted) / np.clip(actual, 1e-8, None))) * 100),
        "R2": float(1 - np.sum((actual - predicted) ** 2) / np.sum((actual - np.mean(actual)) ** 2)),
    }
    plot_actual_vs_predicted(actual, predicted, model_name, prefix=artifacts.artifact_prefix)
    return metrics


def run_pipeline(
    symbol: str,
    period: str,
    model_name: str = "Hybrid",
    benchmark: bool = False,
    train_all: bool | None = None,
) -> dict[str, dict[str, float]]:
    paths = ensure_directories(get_paths())
    raw_path = collect_and_save(symbol, period)
    raw_df = load_dataframe(raw_path)
    featured = add_technical_indicators(raw_df)
    create_feature_visualizations(featured, paths.figures, symbol=symbol)
    featured_path = paths.data_processed / f"{symbol.replace('.', '_').lower()}_featured.csv"
    save_json({"rows": int(len(featured)), "columns": list(featured.columns)}, paths.results / f"{symbol.replace('.', '_').lower()}_featured_dataset_summary.json")
    featured.to_csv(featured_path, index=False)
    artifacts = prepare_dataset(featured, symbol=symbol)

    use_benchmark = benchmark if train_all is None else train_all
    selected_models = list(MODEL_TRAINERS.keys()) if use_benchmark else [model_name]
    results: dict[str, dict[str, float]] = {}
    for model_name in selected_models:
        logger.info("Training %s model", model_name)
        MODEL_TRAINERS[model_name](artifacts)
        results[model_name] = evaluate_trained_model(model_name, artifacts)

    comparison_df = build_comparison_table(results)
    save_comparison_artifacts(comparison_df, prefix=artifacts.artifact_prefix)
    save_evaluation_report(results, prefix=artifacts.artifact_prefix)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hybrid LSTM-Transformer stock market forecasting project")
    parser.add_argument("--symbol", default="RELIANCE.NS", help="Yahoo Finance symbol to use")
    parser.add_argument("--period", default="10y", help="Yahoo Finance history period")
    parser.add_argument("--model", default="Hybrid", choices=list(MODEL_TRAINERS.keys()), help="Model to train for the selected stock")
    parser.add_argument("--benchmark", action="store_true", help="Train all four models for research comparison")
    parser.add_argument("--collect-only", action="store_true", help="Only collect raw data")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.collect_only:
        collect_and_save(args.symbol, args.period)
        return
    run_pipeline(args.symbol, args.period, model_name=args.model, benchmark=args.benchmark)


if __name__ == "__main__":
    main()
