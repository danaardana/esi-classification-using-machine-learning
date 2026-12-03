#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""
02_evaluating_model.py

Mengevaluasi 15 konfigurasi model klasifikasi ESI:
    - 5 weight scenarios: balanced, s1, s2, s3, s4
    - 3 model: Logistic Regression, Random Forest, XGBoost

Input:
    dataset/test.csv

Model:
    model/
    ├── balanced/
    │   ├── logistic_regression/
    │   ├── random_forest/
    │   └── xgboost/
    ├── s1/
    ├── s2/
    ├── s3/
    └── s4/

Feature policy:
    - Demographic: gender / sex
    - Age: age / in_years
    - Chief Complaint: seluruh fitur cc_*
    - Target: esi (kelas 1–5)

Metrik evaluasi:
    - Accuracy
    - Balanced Accuracy
    - Precision Macro
    - Recall Macro
    - F1-Score Macro
    - AUROC Macro (One-vs-Rest)
    - ROC Curve (One-vs-Rest untuk setiap kelas ESI)
    - Confusion Matrix
    - Classification Report

Output:
    evaluation_results/
    ├── balanced/
    │   ├── logistic_regression/
    │   ├── random_forest/
    │   └── xgboost/
    ├── s1/
    ├── s2/
    ├── s3/
    └── s4/
    └── comparison.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


DEFAULT_MODEL_DIR = Path("model")
DEFAULT_TEST_PATH = Path("dataset/test.csv")
DEFAULT_OUTPUT_DIR = Path("evaluation_results")

SCENARIOS = (
    "balanced",
    "weight_1.2",
    "weight_1.5",
    "weight_1.7",
    "weight_2.0",
)

MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)


def load_dataframe(data_path: Path) -> pd.DataFrame:
    """Load the CSV test dataset.

    Reused conceptually from the original evaluate.py load_dataframe(), but
    simplified because the current pipeline evaluates dataset/test.csv only.
    """
    # Evaluasi menggunakan dataset test dalam format CSV.
    if data_path.suffix.lower() != ".csv":
        raise ValueError(f"Format file tidak didukung: {data_path}")

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {data_path}")

    # pandas membaca seluruh data test menjadi DataFrame agar dapat dipilih
    # berdasarkan feature dan target yang tercatat pada metadata model.
    return pd.read_csv(data_path)


def load_model_and_metadata(model_dir: Path):
    """Load model.joblib and metadata.json from one model directory."""
    model_path = model_dir / "model.joblib"
    metadata_path = model_dir / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata tidak ditemukan: {metadata_path}")

    # joblib memuat kembali pipeline/model yang sudah selesai dilatih,
    # termasuk preprocessing yang tersimpan di dalam pipeline.
    model = joblib.load(model_path)

    # Metadata dibaca untuk mengetahui konfigurasi yang digunakan saat training.
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


def get_metadata_config(metadata: dict):
    """Read target, labels, and selected features from training metadata."""
    # Konfigurasi evaluasi mengikuti metadata dari model yang sedang diperiksa,
    # sehingga target dan feature yang digunakan tetap sama dengan saat training.
    try:
        target_col = metadata["target"]["name"]
        labels = [int(label) for label in metadata["target"]["classes"]]
        features = metadata["feature_policy"]["selected_features"]
    except KeyError as exc:
        raise KeyError(
            f"Metadata tidak sesuai schema 01_training_models.py. Key hilang: {exc}"
        ) from exc

    if not features:
        raise ValueError("selected_features pada metadata kosong.")

    return target_col, labels, features


def get_xgb_label_mapping(metadata: dict):
    """Return XGBoost internal-label -> ESI-label mapping, if present."""
    # XGBoost menggunakan label internal 0–4, sehingga mapping dari metadata
    # diperlukan untuk mengembalikan hasil prediksi ke label ESI 1–5.
    mapping = metadata.get("xgb_label_mapping")

    if not mapping:
        return None

    return {int(internal): int(esi) for internal, esi in mapping.items()}


def decode_predictions(y_pred, model_name: str, metadata: dict) -> np.ndarray:
    """Convert model predictions to the final ESI labels 1-5.

    Logistic Regression and Random Forest are expected to predict ESI labels
    directly. XGBoost may use internal labels 0-4, which are decoded using
    xgb_label_mapping from metadata.
    """
    # Ubah prediction menjadi array satu dimensi agar mudah diproses.
    y_pred = np.asarray(y_pred).reshape(-1)

    # Logistic Regression dan Random Forest sudah menggunakan label ESI asli.
    if model_name != "xgboost":
        return y_pred.astype(int)

    mapping = get_xgb_label_mapping(metadata)
    if mapping is None:
        raise ValueError(
            "xgb_label_mapping tidak ditemukan pada metadata XGBoost."
        )

    try:
        return np.array([mapping[int(value)] for value in y_pred], dtype=int)
    except KeyError as exc:
        raise ValueError(
            f"Prediksi XGBoost mengandung internal label yang tidak ada "
            f"di xgb_label_mapping: {exc}"
        ) from exc


def build_probability_matrix(model, X, labels, model_name: str, metadata: dict):
    """Return probabilities with columns ordered according to final ESI labels.

    AUROC requires class probabilities. For XGBoost, the probability columns
    may correspond to internal labels 0-4, so they are reordered into ESI
    labels 1-5 using xgb_label_mapping.
    """
    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            f"Model {model_name} tidak memiliki method predict_proba(), "
            """sehingga AUROC multiclass tidak dapat dihitung."""
        )

    # predict_proba() menghasilkan probabilitas setiap kelas yang dibutuhkan
    # untuk menghitung AUROC multiclass.
    probabilities = np.asarray(model.predict_proba(X))

    if probabilities.ndim != 2:
        raise ValueError(
            f"Bentuk predict_proba() tidak valid untuk {model_name}: "
            f"{probabilities.shape}"
        )

    model_classes = np.asarray(getattr(model, "classes_", []))
    if model_classes.size != probabilities.shape[1]:
        # Some estimators wrapped in a pipeline expose classes_ on the final
        # estimator rather than the pipeline. In that case use the expected
        # class order from the metadata/mapping when possible.
        if model_name == "xgboost":
            mapping = get_xgb_label_mapping(metadata)
            if mapping is not None and len(mapping) == probabilities.shape[1]:
                model_classes = np.array(sorted(mapping.keys()))
            else:
                raise ValueError(
                    f"Tidak dapat menentukan urutan class XGBoost untuk AUROC: "
                    f"classes={model_classes}, probabilities={probabilities.shape}"
                )
        else:
            raise ValueError(
                f"Jumlah classes_ ({model_classes.size}) tidak sama dengan "
                f"jumlah kolom predict_proba() ({probabilities.shape[1]}) "
                f"untuk {model_name}."
            )

    if model_name == "xgboost":
        mapping = get_xgb_label_mapping(metadata)
        probability_by_esi = {}

        for column_index, internal_label in enumerate(model_classes):
            internal_label = int(internal_label)
            if internal_label not in mapping:
                raise ValueError(
                    f"Internal XGBoost label {internal_label} tidak ada "
                    f"di xgb_label_mapping."
                )
            esi_label = mapping[internal_label]
            probability_by_esi[esi_label] = probabilities[:, column_index]

        missing = [label for label in labels if label not in probability_by_esi]
        if missing:
            raise ValueError(
                f"Probability untuk ESI {missing} tidak tersedia pada XGBoost."
            )

        return np.column_stack([probability_by_esi[label] for label in labels])

    # Logistic Regression / Random Forest: map their classes_ directly to ESI.
    probability_by_label = {
        int(label): probabilities[:, column_index]
        for column_index, label in enumerate(model_classes)
    }

    missing = [label for label in labels if label not in probability_by_label]
    if missing:
        raise ValueError(
            f"Probability untuk ESI {missing} tidak tersedia pada {model_name}."
        )

    return np.column_stack([probability_by_label[label] for label in labels])


def calculate_roc_curves(y_true, probabilities, labels):
    """Calculate One-vs-Rest ROC curve data for every ESI class.

    Fungsi ini hanya menambahkan data yang diperlukan untuk visualisasi ROC.
    Logika prediksi dan metrik evaluasi yang sudah ada tidak diubah.

    Untuk setiap kelas ESI:
        - kelas tersebut diperlakukan sebagai positive class;
        - empat kelas lainnya menjadi negative class;
        - FPR dan TPR dihitung dari probability hasil predict_proba().

    Data ROC disimpan sebagai list agar dapat langsung diserialisasi ke JSON
    dan digunakan kembali oleh dashboard tanpa melakukan prediksi ulang.
    """
    roc_results = {}

    for class_index, label in enumerate(labels):
        # One-vs-Rest: kelas ESI saat ini = positive, kelas lainnya = negative.
        y_binary = (y_true == label).astype(int)
        class_probability = probabilities[:, class_index]

        # roc_curve menghasilkan titik-titik kurva berdasarkan threshold
        # probability, sehingga kurva dapat digambar kembali oleh dashboard.
        fpr, tpr, _ = roc_curve(
            y_binary,
            class_probability,
        )

        # AUC per kelas disimpan sebagai informasi tambahan agar dashboard
        # dapat menampilkan nilai AUC pada legenda ROC masing-masing kelas.
        class_auc = roc_auc_score(
            y_binary,
            class_probability,
        )

        roc_results[str(label)] = {
            "fpr": fpr.astype(float).tolist(),
            "tpr": tpr.astype(float).tolist(),
            "auc": float(class_auc),
        }

    return roc_results


def calculate_metrics(y_true, y_pred, probabilities, labels):
    """Calculate the metrics used for five-level ESI evaluation."""
    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # AUROC multiclass dihitung dengan pendekatan One-vs-Rest dan macro average.
    # The probability columns have already been reordered to ESI 1-5.
    auroc = roc_auc_score(
        y_true,
        probabilities,
        labels=labels,
        multi_class="ovr",
        average="macro",
    )

    # Tambahan untuk visualisasi: simpan titik ROC One-vs-Rest untuk setiap
    # kelas ESI. Perhitungan ini menggunakan y_true dan probability yang sama
    # dengan AUROC di atas, sehingga tidak mengubah proses evaluasi utama.
    roc_curves = calculate_roc_curves(
        y_true,
        probabilities,
        labels,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
        output_dict=True,
    )

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "auroc_ovr_macro": float(auroc),
        # Data ROC disimpan per kelas ESI agar dapat diplot langsung oleh
        # dashboard. Nilai AUROC macro di atas tetap menjadi metrik utama.
        "roc_curve": roc_curves,
        "confusion_matrix": cm.astype(int).tolist(),
        "classification_report": report,
    }


def evaluate_one_model(
    scenario: str,
    model_name: str,
    model_dir: Path,
    df_test: pd.DataFrame,
):
    """Evaluate one model using its own metadata configuration."""
    # Setiap model membawa metadata sendiri, sehingga konfigurasi feature dan
    # target dapat digunakan kembali secara konsisten saat evaluasi.
    model, metadata = load_model_and_metadata(model_dir)
    target_col, labels, features = get_metadata_config(metadata)

    missing_columns = [column for column in [target_col, *features] if column not in df_test.columns]
    if missing_columns:
        raise ValueError(
            f"Kolom berikut tidak ditemukan pada test dataset untuk "
            f"{scenario}/{model_name}: "
            f"{missing_columns}"
        )

    df_eval = df_test.copy()
    df_eval[target_col] = pd.to_numeric(df_eval[target_col], errors="coerce")
    df_eval = df_eval[df_eval[target_col].isin(labels)].copy()

    if df_eval.empty:
        raise ValueError(
            f"Tidak ada baris test yang memiliki target ESI valid {labels} "
            f"untuk {scenario}/{model_name}."
        )

    # Pisahkan feature sebagai input model dan target sebagai label sebenarnya.
    X = df_eval[features]
    y_true = df_eval[target_col].astype(int).to_numpy()

    # Model yang sudah dilatih digunakan langsung untuk menghasilkan prediksi
    # pada test set tanpa melakukan training ulang.
    raw_predictions = model.predict(X)
    y_pred = decode_predictions(raw_predictions, model_name, metadata)

    probabilities = build_probability_matrix(
        model, X, labels, model_name, metadata
    )

    metrics = calculate_metrics(y_true, y_pred, probabilities, labels)

    return {
        "scenario": scenario,
        "model": model_name,
        "model_type": metadata.get("model_type", model_name),
        "test_rows": int(len(df_eval)),
        "target": target_col,
        "labels": labels,
        "features": features,
        "evaluation_policy": metadata.get("evaluation_policy", {}),
        "metrics": metrics,
    }


def save_model_result(result: dict, output_dir: Path):
    """Save one model's evaluation result as metrics.json."""
    # Pisahkan hasil berdasarkan scenario dan model agar 15 konfigurasi
    # tidak saling menimpa ketika disimpan.
    model_output_dir = output_dir / result["scenario"] / result["model"]
    model_output_dir.mkdir(parents=True, exist_ok=True)

    output_path = model_output_dir / "metrics.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return output_path


def save_comparison(results: list, output_dir: Path):
    """Save a compact comparison table for all models."""
    rows = []

    # Setiap result mewakili satu kombinasi scenario dan model.
    for result in results:
        metrics = result["metrics"]
        rows.append(
            {
                "scenario": result["scenario"],
                "model": result["model"],
                "test_rows": result["test_rows"],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro": metrics["recall_macro"],
                "f1_macro": metrics["f1_macro"],
                "auroc_ovr_macro": metrics["auroc_ovr_macro"],
            }
        )

    comparison = pd.DataFrame(rows)
    output_path = output_dir / "comparison.csv"
    comparison.to_csv(output_path, index=False)
    return output_path


def print_result(result: dict):
    """Print one model's evaluation summary."""
    metrics = result["metrics"]

    print("\n" + "=" * 60)
    print(
        f" EVALUATION RESULTS: "
        f"{result['scenario'].upper()} / {result['model'].upper()}"
    )
    print("=" * 60)
    print(f"Rows evaluated      : {result['test_rows']}")
    print(f"Accuracy            : {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy   : {metrics['balanced_accuracy']:.4f}")
    print(f"Precision (Macro)   : {metrics['precision_macro']:.4f}")
    print(f"Recall (Macro)      : {metrics['recall_macro']:.4f}")
    print(f"F1-Score (Macro)    : {metrics['f1_macro']:.4f}")
    print(f"AUROC (OvR, Macro)  : {metrics['auroc_ovr_macro']:.4f}")
    print("-" * 60)
    print("Confusion Matrix:")
    print(f"Labels: {result['labels']}")
    print(np.array(metrics["confusion_matrix"]))
    print("=" * 60)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate 5 weight scenarios × 3 ESI models (15 configurations)."
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=DEFAULT_TEST_PATH,
        help="Path ke dataset test CSV (default: dataset/test.csv).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Folder yang berisi lima scenario model (default: model/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Folder output evaluasi (default: evaluation_results/).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("Loading test dataset...")
    df_test = load_dataframe(args.test_path)
    print(f"Test dataset loaded: {len(df_test)} rows")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    failed_models = []

    # Evaluasi seluruh kombinasi scenario dan model (5 × 3 = 15 konfigurasi).
    for scenario in SCENARIOS:
        for model_name in MODEL_NAMES:
            model_dir = args.model_dir / scenario / model_name

            try:
                print(f"\\nEvaluating {scenario}/{model_name}...")
                result = evaluate_one_model(
                    scenario,
                    model_name,
                    model_dir,
                    df_test,
                )
                output_path = save_model_result(result, args.output_dir)
                print_result(result)
                print(f"Saved: {output_path}")
                results.append(result)
            except Exception as exc:
                failed_models.append((scenario, model_name, str(exc)))
                print(f"[ERROR] {scenario}/{model_name}: {exc}")

    if results:
        comparison_path = save_comparison(results, args.output_dir)
        print(f"\nComparison saved: {comparison_path}")

    if failed_models:
        print("\nModel evaluation errors:")
        for scenario, model_name, error in failed_models:
            print(f"- {scenario}/{model_name}: {error}")

        # A partial evaluation is not considered a successful complete run.
        if not results:
            raise RuntimeError("Tidak ada model yang berhasil dievaluasi.")

        raise RuntimeError(
            "Evaluasi selesai sebagian. Periksa error model di atas."
        )

    print("\nAll 15 model configurations evaluated successfully.")


if __name__ == "__main__":
    main()
