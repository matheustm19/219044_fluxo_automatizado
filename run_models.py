#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Avalia quatro regressores em 5-folds repetidos com cinco sementes.

Uso: python run_models.py [--data data/data.csv] [--output results.json]
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from read_data import read_data

DEFAULT_SEEDS = [42, 123, 2024, 31415, 271828]
N_SPLITS = 5


def json_number(value: float) -> float | None:
    """Converte números numpy para JSON e representa não-finitos como null."""
    value = float(value)
    return value if np.isfinite(value) else None


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int | None]:
    """Calcula R², RMSE e MAPE percentual; MAPE exclui alvos zero."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    nonzero = y_true != 0
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
        if np.any(nonzero)
        else float("nan")
    )
    return {
        "r2": json_number(r2_score(y_true, y_pred)),
        "rmse": json_number(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_percent": json_number(mape),
        "mae": json_number(mean_absolute_error(y_true, y_pred)),
        "n_samples": int(y_true.size),
        "zero_targets_excluded_from_mape": int(np.count_nonzero(~nonzero)),
    }


def build_models(seed: int) -> dict[str, object]:
    """Cria estimadores; escala dentro de cada fold para evitar vazamento."""
    return {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "knn_regressor": make_pipeline(
            StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance", p=2)
        ),
        # UCS é contínua: usa-se SVR (regressão), equivalente de SVC para regressão.
        "svr_rbf": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale")),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            random_state=seed,
            n_jobs=-1,
            max_features=1.0,
            min_samples_leaf=1,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data" / "data.csv")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results.json")
    parser.add_argument("--seeds", type=int, nargs=5, default=DEFAULT_SEEDS,
                        metavar=("S1", "S2", "S3", "S4", "S5"),
                        help="cinco sementes inteiras distintas (padrão: 42 123 2024 31415 271828)")
    args = parser.parse_args()
    if len(set(args.seeds)) != 5:
        parser.error("as cinco sementes devem ser distintas")
    if not args.data.is_file():
        parser.error(f"CSV não encontrado: {args.data}")

    # read_data fornece uma divisão treino/teste. Reunimos ambas as partes para que
    # os 5 folds avaliem todas as observações, sem descartar o holdout de 25%.
    loaded = read_data(path=str(args.data), test_size=0.25, random_state=42)
    X = np.concatenate([loaded["X_train"], loaded["X_test"]], axis=0)
    y = np.concatenate([loaded["y_train"].reshape(-1), loaded["y_test"].reshape(-1)], axis=0)
    feature_names = [str(name) for name in loaded["feature_names"]]
    target_names = [str(name) for name in loaded["target_names"]]
    if len(X) < N_SPLITS:
        parser.error(f"são necessárias ao menos {N_SPLITS} linhas; foram encontradas {len(X)}")

    all_runs: list[dict[str, object]] = []
    grouped: dict[str, dict[str, list[float]]] = {}
    for seed in args.seeds:
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        models = build_models(seed)
        for model_name, estimator in models.items():
            fold_results = []
            for fold_number, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
                estimator.fit(X[train_idx], y[train_idx])
                predictions = estimator.predict(X[test_idx])
                metrics = regression_metrics(y[test_idx], predictions)
                fold_results.append({
                    "fold": fold_number,
                    "train_indices": train_idx.tolist(),
                    "test_indices": test_idx.tolist(),
                    "metrics": metrics,
                    "y_true": y[test_idx].astype(float).tolist(),
                    "y_pred": np.asarray(predictions, dtype=float).reshape(-1).tolist(),
                })
                grouped.setdefault(model_name, {"r2": [], "rmse": [], "mape_percent": []})
                for metric_name in ("r2", "rmse", "mape_percent"):
                    metric_value = metrics[metric_name]
                    if metric_value is not None:
                        grouped[model_name][metric_name].append(float(metric_value))
            all_runs.append({
                "model": model_name,
                "seed": int(seed),
                "folds": fold_results,
                "fold_metric_summary": {
                    metric_name: {
                        "mean": json_number(np.mean(values)),
                        "std": json_number(np.std(values, ddof=1)),
                    }
                    for metric_name, values in {
                        key: [float(fold["metrics"][key]) for fold in fold_results
                              if fold["metrics"][key] is not None]
                        for key in ("r2", "rmse", "mape_percent")
                    }.items()
                },
            })

    summaries = {}
    for model_name, metric_groups in grouped.items():
        summaries[model_name] = {}
        for metric_name, values in metric_groups.items():
            summaries[model_name][metric_name] = {
                "mean_across_all_25_folds": json_number(np.mean(values)),
                "std_across_all_25_folds": json_number(np.std(values, ddof=1)),
                "mean_by_seed": {
                    str(seed): json_number(np.mean([
                        float(fold["metrics"][metric_name])
                        for run in all_runs if run["model"] == model_name and run["seed"] == seed
                        for fold in run["folds"] if fold["metrics"][metric_name] is not None
                    ]))
                    for seed in args.seeds
                },
            }

    output = {
        "metadata": {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_name": loaded.get("name"),
            "source_csv": str(args.data.resolve()),
            "dataset_reference": loaded.get("reference"),
            "rows_used": int(len(X)),
            "features": feature_names,
            "target": target_names,
            "cv": {"strategy": "KFold", "n_splits": N_SPLITS, "shuffle": True,
                   "seeds": [int(seed) for seed in args.seeds], "runs_per_model": len(args.seeds)},
            "data_handling": (
                "read_data() was called; its train and test portions were recombined before CV, "
                "so every complete observation participates in the repeated 5-fold evaluation. "
                "Fold preprocessing is fitted within each training fold via Pipeline."
            ),
            "metrics": {
                "r2": "coefficient of determination; larger is better",
                "rmse": "root mean squared error, in target units; smaller is better",
                "mape_percent": "mean absolute percentage error (percent); zero targets excluded",
                "mae": "mean absolute error, in target units; included per fold",
            },
            "software": {"python": platform.python_version(), "numpy": np.__version__,
                         "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
            "model_configuration": {
                "linear_regression": "StandardScaler + LinearRegression",
                "knn_regressor": "StandardScaler + KNeighborsRegressor(n_neighbors=5, weights=distance, p=2)",
                "svr_rbf": "StandardScaler + SVR(kernel=rbf, C=10, epsilon=0.1, gamma=scale); SVR is used because UCS is continuous",
                "random_forest": "RandomForestRegressor(n_estimators=300, max_features=1.0, min_samples_leaf=1, n_jobs=-1); random_state is the run seed",
            },
        },
        "summary": summaries,
        "runs": all_runs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"Dataset: {loaded.get('name')} | {len(X)} linhas | {len(feature_names)} atributos")
    print(f"CV: {N_SPLITS}-fold x {len(args.seeds)} sementes = {N_SPLITS * len(args.seeds)} folds por modelo")
    print(f"Sementes: {', '.join(map(str, args.seeds))}")
    print("\nResumo médio sobre todos os folds (MAPE em %):")
    print(f"{'Modelo':<20} {'R²':>10} {'RMSE':>12} {'MAPE %':>12}")
    for model_name, metrics in summaries.items():
        print(f"{model_name:<20} {metrics['r2']['mean_across_all_25_folds']:>10.4f} "
              f"{metrics['rmse']['mean_across_all_25_folds']:>12.4f} "
              f"{metrics['mape_percent']['mean_across_all_25_folds']:>12.4f}")
    print(f"\nResultados detalhados salvos em: {args.output.resolve()}")


if __name__ == "__main__":
    main()
