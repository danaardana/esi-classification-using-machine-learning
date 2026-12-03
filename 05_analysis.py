#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
05_analysis.py

Membandingkan tiga representasi Chief Complaint (CC):
    1. All CC
    2. Top-K CC
    3. Common CC

Setiap representasi dibandingkan pada tiga model:
    - Logistic Regression
    - Random Forest
    - XGBoost

Class weight untuk baseline All CC ditetapkan menggunakan hasil analisis
class-weight sebelumnya, yaitu weight_1.2.

Input hasil:
    - evaluation_results/weight_1.2/<model>/metrics.json
    - analysis_results/top_k/<model>/metrics.json
    - analysis_results/common_cc/<model>/metrics.json

Output:
    analysis_results/
    ├── all_cc/
    │   └── reference.json
    └── comparison.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_EVALUATION_DIR = Path("evaluation_results")
DEFAULT_ANALYSIS_DIR = Path("analysis_results")
DEFAULT_MODEL_DIR = Path("model")

# Weight yang digunakan untuk baseline All CC.
CLASS_WEIGHT_SCENARIO = "weight_1.2"

MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)

SCENARIO_ORDER = {
    "all_cc": 0,
    "top_k": 1,
    "common_cc": 2,
}


def load_json(path: Path) -> dict:
    """Membaca satu file JSON hasil training atau evaluasi."""
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_metric(data: dict, name: str):
    """Mengambil nilai metrik dari format hasil evaluasi."""
    metrics = data.get("metrics", data)
    return metrics.get(name, np.nan)


def get_triage_value(data: dict, error_type: str, key: str):
    """Mengambil count/rate undertriage atau overtriage."""
    errors = data.get("triage_errors", {})
    error_data = errors.get(error_type, {})
    return error_data.get(key, np.nan)


def load_all_cc_results(
    evaluation_dir: Path,
    analysis_dir: Path,
    model_dir: Path,
):
    """Mengambil hasil All CC dari evaluasi weight_1.2."""
    results = []

    for model_name in MODEL_NAMES:
        metrics_path = (
            evaluation_dir
            / CLASS_WEIGHT_SCENARIO
            / model_name
            / "metrics.json"
        )

        data = load_json(metrics_path)

        # Pastikan hasil yang dibandingkan memang berasal dari weight 1.2.
        scenario = data.get("scenario")
        if scenario and scenario != CLASS_WEIGHT_SCENARIO:
            raise ValueError(
                f"Scenario tidak sesuai pada {metrics_path}: {scenario}"
            )

        model_path = (
            model_dir
            / CLASS_WEIGHT_SCENARIO
            / model_name
        )
        metadata_path = model_path / "metadata.json"

        metadata = load_json(metadata_path)
        feature_policy = metadata.get("feature_policy", {})
        features = feature_policy.get("selected_features", [])

        results.append(
            {
                "scenario": "all_cc",
                "model": model_name,
                "test_rows": data.get(
                    "test_rows",
                    data.get("rows_evaluated", np.nan),
                ),
                "feature_count": len(features),
                "metrics": data.get("metrics", data),
                "triage_errors": data.get("triage_errors", {}),
                "class_weight_scenario": CLASS_WEIGHT_SCENARIO,
                "class_weights": metadata.get("training", {}).get(
                    "class_weights",
                    metadata.get("class_weights"),
                ),
                "features": features,
                "metrics_path": str(metrics_path),
                "model_path": str(model_path / "model.joblib"),
            }
        )

    reference_dir = analysis_dir / "all_cc"
    reference_dir.mkdir(parents=True, exist_ok=True)

    reference = {
        "scenario": "all_cc",
        "class_weight_scenario": CLASS_WEIGHT_SCENARIO,
        "models": [
            {
                "model": result["model"],
                "model_path": result["model_path"],
                "metrics_path": result["metrics_path"],
                "feature_count": result["feature_count"],
                "features": result["features"],
            }
            for result in results
        ],
    }

    with (reference_dir / "reference.json").open("w", encoding="utf-8") as file:
        json.dump(reference, file, indent=2, ensure_ascii=False)

    return results


def load_feature_scenario_results(
    analysis_dir: Path,
    scenario: str,
):
    """Mengambil hasil evaluasi Top-K atau Common dari script 03/04."""
    results = []

    for model_name in MODEL_NAMES:
        metrics_path = (
            analysis_dir
            / scenario
            / model_name
            / "metrics.json"
        )

        data = load_json(metrics_path)
        training = data.get("training", {})

        results.append(
            {
                "scenario": scenario,
                "model": model_name,
                "test_rows": data.get("test_rows", np.nan),
                "feature_count": len(data.get("features", [])),
                "metrics": data.get("metrics", {}),
                "triage_errors": data.get("triage_errors", {}),
                "class_weight_scenario": training.get(
                    "class_weight_scenario"
                ),
                "class_weights": training.get("class_weights"),
                "features": data.get("features", []),
                "metrics_path": str(metrics_path),
            }
        )

    return results


def build_comparison(results: list) -> pd.DataFrame:
    """Menyusun hasil menjadi satu tabel perbandingan."""
    rows = []

    for result in results:
        rows.append(
            {
                "scenario": result["scenario"],
                "model": result["model"],
                "class_weight_scenario": result["class_weight_scenario"],
                "test_rows": result["test_rows"],
                "feature_count": result["feature_count"],
                "accuracy": get_metric(result, "accuracy"),
                "balanced_accuracy": get_metric(
                    result, "balanced_accuracy"
                ),
                "precision_macro": get_metric(
                    result, "precision_macro"
                ),
                "recall_macro": get_metric(result, "recall_macro"),
                "f1_macro": get_metric(result, "f1_macro"),
                "auroc_ovr_macro": get_metric(
                    result, "auroc_ovr_macro"
                ),
                "undertriage_count": get_triage_value(
                    result, "undertriage", "count"
                ),
                "undertriage_rate": get_triage_value(
                    result, "undertriage", "rate"
                ),
                "overtriage_count": get_triage_value(
                    result, "overtriage", "count"
                ),
                "overtriage_rate": get_triage_value(
                    result, "overtriage", "rate"
                ),
            }
        )

    comparison = pd.DataFrame(rows)
    comparison["_scenario_order"] = comparison["scenario"].map(
        SCENARIO_ORDER
    )
    comparison["_model_order"] = comparison["model"].map(
        {name: i for i, name in enumerate(MODEL_NAMES)}
    )

    return (
        comparison.sort_values(["_scenario_order", "_model_order"])
        .drop(columns=["_scenario_order", "_model_order"])
        .reset_index(drop=True)
    )


def main():
    """Memuat hasil All CC, Top-K, dan Common lalu membuat comparison."""
    parser = argparse.ArgumentParser(
        description=(
            "Membandingkan All CC, Top-K CC, dan Common CC "
            "dengan baseline All CC weight_1.2."
        )
    )
    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=DEFAULT_EVALUATION_DIR,
    )
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=DEFAULT_ANALYSIS_DIR,
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
    )
    args = parser.parse_args()

    all_results = load_all_cc_results(
        args.evaluation_dir,
        args.analysis_dir,
        args.model_dir,
    )

    top_k_results = load_feature_scenario_results(
        args.analysis_dir,
        "top_k",
    )
    common_results = load_feature_scenario_results(
        args.analysis_dir,
        "common_cc",
    )

    results = all_results + top_k_results + common_results

    expected = len(MODEL_NAMES) * 3
    if len(results) != expected:
        raise RuntimeError(
            f"Hasil tidak lengkap: ditemukan {len(results)}, "
            f"diharapkan {expected}."
        )

    comparison = build_comparison(results)
    output_path = args.analysis_dir / "comparison.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False)

    print("=" * 70)
    print("05 — ANALYSIS SELESAI")
    print("=" * 70)
    print(f"All CC weight : {CLASS_WEIGHT_SCENARIO}")
    print(f"Comparison    : {output_path}")
    print(f"Total hasil   : {len(results)}")

    print("\nKondisi yang dibandingkan:")
    print("  - All CC   (weight_1.2)")
    print("  - Top-K CC (weight_1.2)")
    print("  - Common CC (weight_1.2)")


if __name__ == "__main__":
    main()
