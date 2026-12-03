#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
03_top_k.py

Melakukan eksperimen feature representation Top-K Chief Complaint (CC)
untuk klasifikasi 5 tingkat ESI.

Top-K CC dipilih berdasarkan frekuensi tertinggi pada training data.

Model yang digunakan:
    1. Logistic Regression
    2. Random Forest
    3. XGBoost

Alur:
    1. Memuat train dan test dataset.
    2. Menentukan fitur Top-K dari training data.
    3. Melakukan basic cleaning pada fitur.
    4. Melatih ulang ketiga model menggunakan fitur Top-K.
    5. Mengevaluasi model pada test data.
    6. Menyimpan feature selection, model, metadata, dan metrics.
"""



import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

DEFAULT_TRAIN_PATH = Path("dataset/train.csv")
DEFAULT_TEST_PATH = Path("dataset/test.csv")
DEFAULT_MODEL_DIR = Path("model")
DEFAULT_OUTPUT_DIR = Path("analysis_results")
MODEL_NAMES = ("logistic_regression", "random_forest", "xgboost")
DEFAULT_TOP_K = 20
ESI_LABELS = [1, 2, 3, 4, 5]

# Class weight yang sudah dipilih dari analisis 01-02.
CLASS_WEIGHT_SCENARIO = "weight_1.2"
CLASS_WEIGHTS = {
    1: 1.2,
    2: 1.0,
    3: 1.0,
    4: 1.0,
    5: 1.2,
}


def load_dataframe(data_path: Path) -> pd.DataFrame:
    """Memuat dataset CSV."""
    if data_path.suffix.lower() != ".csv":
        raise ValueError(f"Format file tidak didukung: {data_path}")

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {data_path}"
        )

    # Baca CSV menjadi DataFrame agar dataset dapat diproses oleh pandas.
    return pd.read_csv(data_path)


def load_model_and_metadata(model_dir: Path):
    """Memuat model.joblib dan metadata.json."""
    model_path = model_dir / "model.joblib"
    metadata_path = model_dir / "metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata tidak ditemukan: {metadata_path}"
        )

    # Muat pipeline/model baseline yang menjadi sumber estimator dan metadata.
    model = joblib.load(model_path)

    # Metadata menyimpan target, fitur, dan mapping label yang dibutuhkan eksperimen.
    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


def get_target_and_base_features(metadata: dict):
    """Mengambil target dan feature baseline dari metadata."""
    try:
        target_col = metadata["target"]["name"]
        labels = [int(label) for label in metadata["target"]["classes"]]
        selected_features = metadata["feature_policy"]["selected_features"]
    except KeyError as exc:
        raise KeyError(
            f"Metadata tidak sesuai schema 01_training_models.py: {exc}"
        ) from exc

    if not selected_features:
        raise ValueError("selected_features pada metadata kosong.")

    return target_col, labels, selected_features


def find_age_feature(columns):
    """Menentukan kolom umur."""
    for candidate in ("age", "in_years"):
        if candidate in columns:
            return candidate
    return None


def find_sex_feature(columns):
    """Menentukan kolom gender/sex."""
    for candidate in ("gender", "sex"):
        if candidate in columns:
            return candidate
    return None


def get_cc_features(columns):
    """Mengambil seluruh fitur dengan prefix cc_."""
    return sorted(
        column
        for column in columns
        if column.lower().startswith("cc_")
    )


def get_explicit_cc_features(columns):
    """Mengambil CC dan mengecualikan cc_other."""
    return [
        column
        for column in get_cc_features(columns)
        if column.lower() != "cc_other"
    ]


def validate_basic_columns(df_train, df_test, target_col):
    """Memastikan target tersedia pada train dan test."""
    for data_name, dataframe in (
        ("train", df_train),
        ("test", df_test),
    ):
        if target_col not in dataframe.columns:
            raise ValueError(
                f"Kolom target '{target_col}' tidak ditemukan pada "
                f"{data_name}.csv."
            )


def prepare_target(dataframe: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Memastikan target hanya ESI 1-5."""
    result = dataframe.copy()

    result[target_col] = pd.to_numeric(
        result[target_col],
        errors="coerce",
    )

    result = result[result[target_col].isin(ESI_LABELS)].copy()

    if result.empty:
        raise ValueError(
            f"Tidak ada data dengan target ESI valid {ESI_LABELS}."
        )

    return result


def clean_scenario_features(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    features: list,
):
    """
    Meniru basic cleaning dari 01_training_model.py.

    - Inf/-Inf diubah menjadi NaN.
    - Kolom yang seluruh nilainya NaN pada training dibuang.
    - Test mengikuti feature set hasil training.
    """
    train = df_train.copy()
    test = df_test.copy()

    train[features] = train[features].replace(
        [np.inf, -np.inf],
        np.nan,
    )
    test[features] = test[features].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    all_nan_columns = [
        feature
        for feature in features
        if train[feature].isna().all()
    ]

    if all_nan_columns:
        train = train.drop(columns=all_nan_columns)
        test = test.drop(columns=all_nan_columns)

    cleaned_features = [
        feature
        for feature in features
        if feature not in all_nan_columns
    ]

    if not cleaned_features:
        raise ValueError(
            "Tidak ada feature tersisa setelah basic cleaning."
        )

    return train, test, cleaned_features, all_nan_columns


def calculate_cc_frequency(
    dataframe: pd.DataFrame,
    cc_features: list,
):
    """Menghitung jumlah record yang memiliki setiap CC."""
    if not cc_features:
        raise ValueError("Tidak ditemukan fitur cc_*.")

    frequencies = {}

    # Hitung jumlah record training yang memiliki setiap Chief Complaint.
    for feature in cc_features:
        values = pd.to_numeric(
            dataframe[feature],
            errors="coerce",
        ).fillna(0)

        frequencies[feature] = int((values > 0).sum())

    return frequencies


def select_top_k_cc(
    dataframe: pd.DataFrame,
    cc_features: list,
    k: int,
):
    """Memilih K CC dengan frekuensi tertinggi."""
    frequencies = calculate_cc_frequency(
        dataframe,
        cc_features,
    )

    # Urutkan CC dari frekuensi tertinggi ke terendah.
    # Nama fitur digunakan sebagai tie-breaker agar urutan tetap konsisten
    # ketika beberapa CC memiliki frekuensi yang sama.
    ranked = sorted(
        frequencies.items(),
        key=lambda item: (-item[1], item[0]),
    )

    # Ambil hanya K CC dengan peringkat tertinggi sebagai fitur Top-K.
    selected = [
        feature
        for feature, _ in ranked[:k]
    ]

    return selected, frequencies


def extract_estimator(model, model_name: str):
    """
    Mengambil estimator terakhir dari baseline model.

    Hyperparameter estimator kemudian dipertahankan melalui clone().
    """
    # Pipeline baseline menyimpan estimator pada step terakhir.
    if hasattr(model, "steps") and model.steps:
        return model.steps[-1][1]

    if (
        model_name == "logistic_regression"
        and isinstance(model, LogisticRegression)
    ):
        return model

    if (
        model_name == "random_forest"
        and isinstance(model, RandomForestClassifier)
    ):
        return model

    if (
        XGBClassifier is not None
        and isinstance(model, XGBClassifier)
    ):
        return model

    raise TypeError(
        f"Tidak dapat mengambil estimator dari model {model_name}. "
        "Pastikan model.joblib berasal dari 01_training_models.py."
    )


def build_preprocessor(features: list):
    """
    Membuat preprocessing yang konsisten dengan baseline 01.

    Numeric:
        median imputation + StandardScaler

    Categorical:
        most-frequent imputation + OneHotEncoder
    """
    numeric_features = []
    categorical_features = []

    for feature in features:
        if feature.startswith("cc_"):
            numeric_features.append(feature)
        elif feature in ("age", "in_years"):
            numeric_features.append(feature)
        else:
            categorical_features.append(feature)

    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median"),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
            ]
        )

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_features,
            )
        )

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent"),
                ),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                    ),
                ),
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            )
        )

    if not transformers:
        raise ValueError(
            "Tidak ada feature yang dapat diproses."
        )

    return (
        ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        ),
        numeric_features,
        categorical_features,
    )


def get_xgb_label_mapping(metadata: dict):
    """Mengambil mapping internal XGBoost ke ESI."""
    mapping = metadata.get("xgb_label_mapping")

    if not mapping:
        return {
            0: 1,
            1: 2,
            2: 3,
            3: 4,
            4: 5,
        }

    return {
        int(internal): int(esi)
        for internal, esi in mapping.items()
    }


def prepare_training_target(y, model_name: str):
    """XGBoost memakai label 0-4; model lain memakai ESI 1-5."""
    y = np.asarray(y).astype(int)

    if model_name == "xgboost":
        return y - 1

    return y


def decode_scenario_predictions(
    predictions,
    model_name: str,
    metadata: dict,
):
    """Mengubah prediksi internal menjadi ESI 1-5."""
    predictions = np.asarray(
        predictions
    ).reshape(-1)

    if model_name != "xgboost":
        return predictions.astype(int)

    mapping = get_xgb_label_mapping(metadata)

    try:
        return np.array(
            [
                mapping[int(value)]
                for value in predictions
            ],
            dtype=int,
        )
    except KeyError as exc:
        raise ValueError(
            f"Internal label XGBoost tidak ditemukan: {exc}"
        ) from exc


def build_probability_matrix(
    model,
    X,
    model_name: str,
    metadata: dict,
):
    """Menghasilkan probability matrix dengan urutan ESI 1-5."""
    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            f"Model {model_name} tidak memiliki predict_proba()."
        )

    probabilities = np.asarray(
        model.predict_proba(X)
    )

    model_classes = np.asarray(
        getattr(model, "classes_", [])
    )

    if model_classes.size != probabilities.shape[1]:
        raise ValueError(
            "Jumlah classes_ tidak sama dengan jumlah kolom probability."
        )

    if model_name == "xgboost":
        mapping = get_xgb_label_mapping(metadata)
        probability_by_esi = {}

        for index, internal_label in enumerate(model_classes):
            internal_label = int(internal_label)

            if internal_label not in mapping:
                raise ValueError(
                    f"Label internal XGBoost {internal_label} "
                    "tidak ditemukan dalam mapping."
                )

            probability_by_esi[
                mapping[internal_label]
            ] = probabilities[:, index]

    else:
        probability_by_esi = {
            int(label): probabilities[:, index]
            for index, label in enumerate(model_classes)
        }

    missing_labels = [
        label
        for label in ESI_LABELS
        if label not in probability_by_esi
    ]

    if missing_labels:
        raise ValueError(
            f"Probability tidak memiliki kelas ESI: {missing_labels}"
        )

    return np.column_stack(
        [
            probability_by_esi[label]
            for label in ESI_LABELS
        ]
    )


def calculate_roc_curves(
    y_true,
    probabilities,
):
    """
    Menghitung ROC curve One-vs-Rest untuk setiap kelas ESI 1-5.

    Catatan:
        - Menggunakan y_true dan probability matrix yang sama dengan AUROC.
        - Tidak mengubah proses prediksi atau metrik evaluasi yang sudah ada.
        - FPR dan TPR disimpan agar ROC curve dapat digambar kembali
          oleh dashboard tanpa melakukan evaluasi ulang model.
    """
    roc_curves = {}

    for index, esi_label in enumerate(ESI_LABELS):
        # Ubah target menjadi binary: kelas ESI yang sedang dievaluasi
        # versus seluruh kelas ESI lainnya (One-vs-Rest).
        y_binary = (np.asarray(y_true) == esi_label).astype(int)

        fpr, tpr, _ = roc_curve(
            y_binary,
            probabilities[:, index],
        )

        # AUC per kelas dihitung dari kurva ROC yang sama.
        auc = roc_auc_score(
            y_binary,
            probabilities[:, index],
        )

        roc_curves[str(esi_label)] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "auc": float(auc),
        }

    return roc_curves


def calculate_standard_metrics(
    y_true,
    y_pred,
    probabilities,
):
    """Menghitung metrik utama evaluasi."""
    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        labels=ESI_LABELS,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        labels=ESI_LABELS,
        average="macro",
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        labels=ESI_LABELS,
        average="macro",
        zero_division=0,
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=ESI_LABELS,
    )

    auroc = roc_auc_score(
        y_true,
        probabilities,
        labels=ESI_LABELS,
        multi_class="ovr",
        average="macro",
    )

    # Simpan titik ROC per kelas agar kurva ROC dapat divisualisasikan
    # tanpa mengubah atau menghitung ulang proses evaluasi utama.
    roc_curves = calculate_roc_curves(
        y_true,
        probabilities,
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=ESI_LABELS,
        zero_division=0,
        output_dict=True,
    )

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "precision_macro": float(
            precision
        ),
        "recall_macro": float(
            recall
        ),
        "f1_macro": float(f1),
        "auroc_ovr_macro": float(auroc),
        "roc_curve": roc_curves,
        "confusion_matrix": (
            cm.astype(int).tolist()
        ),
        "classification_report": report,
    }


def calculate_triage_errors(y_true, y_pred):
    """
    Menghitung undertriage dan overtriage.

    Undertriage:
        predicted ESI > actual ESI

    Overtriage:
        predicted ESI < actual ESI
    """
    y_true = np.asarray(
        y_true
    ).astype(int)

    y_pred = np.asarray(
        y_pred
    ).astype(int)

    under_mask = y_pred > y_true
    over_mask = y_pred < y_true
    correct_mask = y_pred == y_true

    total = len(y_true)

    under_count = int(
        under_mask.sum()
    )

    over_count = int(
        over_mask.sum()
    )

    correct_count = int(
        correct_mask.sum()
    )

    under_by_actual = {}
    over_by_actual = {}

    for label in ESI_LABELS:
        actual_mask = y_true == label
        actual_count = int(
            actual_mask.sum()
        )

        under_count_label = int(
            (
                under_mask
                & actual_mask
            ).sum()
        )

        over_count_label = int(
            (
                over_mask
                & actual_mask
            ).sum()
        )

        under_by_actual[str(label)] = {
            "count": under_count_label,
            "rate": (
                float(
                    under_count_label
                    / actual_count
                )
                if actual_count
                else 0.0
            ),
            "actual_rows": actual_count,
        }

        over_by_actual[str(label)] = {
            "count": over_count_label,
            "rate": (
                float(
                    over_count_label
                    / actual_count
                )
                if actual_count
                else 0.0
            ),
            "actual_rows": actual_count,
        }

    return {
        "undertriage": {
            "count": under_count,
            "rate": (
                float(
                    under_count
                    / total
                )
                if total
                else 0.0
            ),
            "by_actual_esi": under_by_actual,
        },
        "overtriage": {
            "count": over_count,
            "rate": (
                float(
                    over_count
                    / total
                )
                if total
                else 0.0
            ),
            "by_actual_esi": over_by_actual,
        },
        "correct_predictions": correct_count,
        "error_count": (
            under_count + over_count
        ),
        "error_rate": (
            float(
                (under_count + over_count)
                / total
            )
            if total
            else 0.0
        ),
        "total_rows": total,
    }


def train_scenario_model(
    model_name: str,
    baseline_model_dir: Path,
    features: list,
    df_train: pd.DataFrame,
    target_col: str,
):
    """
    Melatih model baru untuk satu scenario.

    LR/RF:
        Menggunakan CLASS_WEIGHTS yang dipilih dari analisis class weight.

    XGBoost:
        Menggunakan CLASS_WEIGHTS sebagai sample_weight saat fit.
    """
    base_model, metadata = load_model_and_metadata(
        baseline_model_dir
    )

    base_estimator = extract_estimator(
        base_model,
        model_name,
    )

    # Clone membuat model baru dengan hyperparameter yang sama seperti baseline,
    # sehingga training Top-K dimulai dari konfigurasi model yang konsisten.
    estimator = clone(
        base_estimator
    )

    # Terapkan class weight 1.2 yang sama pada setiap model agar eksperimen
    # Top-K/Common tidak mengulang seluruh skenario class weight.
    if model_name in ("logistic_regression", "random_forest"):
        estimator.set_params(class_weight=CLASS_WEIGHTS)

    (
        preprocessor,
        numeric_features,
        categorical_features,
    ) = build_preprocessor(features)

    # Gabungkan preprocessing dan model dalam satu Pipeline agar langkah
    # preprocessing yang sama otomatis diterapkan saat training maupun prediksi.
    pipeline = Pipeline(
        steps=[
            (
                "preprocess",
                preprocessor,
            ),
            (
                "model",
                estimator,
            ),
        ]
    )

    # Ambil hanya fitur yang sudah terpilih untuk membentuk data input training.
    X_train = df_train[features]

    # Simpan label ESI asli untuk menghitung bobot, lalu ubah label ke format
    # internal model jika diperlukan.
    y_train_labels = df_train[target_col].astype(int).to_numpy()
    y_train = prepare_training_target(
        y_train_labels,
        model_name,
    )

    if model_name == "xgboost":
        # XGBoost menerima bobot per baris, sehingga bobot class weight
        # dikonversi menjadi sample weight berdasarkan label ESI asli.
        sample_weights = compute_sample_weight(
            class_weight=CLASS_WEIGHTS,
            y=y_train_labels,
        )

        # Fit menjalankan preprocessing lalu melatih XGBoost menggunakan
        # feature Top-K dan class weight 1.2 yang sudah dipilih.
        pipeline.fit(
            X_train,
            y_train,
            model__sample_weight=sample_weights,
        )
    else:
        # Untuk Logistic Regression dan Random Forest, training dilakukan
        # langsung melalui Pipeline menggunakan feature Top-K.
        pipeline.fit(
            X_train,
            y_train,
        )

    training_info = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "train_rows": int(len(df_train)),
        "class_distribution": {
            str(label): int(
                (df_train[target_col] == label).sum()
            )
            for label in ESI_LABELS
        },
        "class_weight_scenario": CLASS_WEIGHT_SCENARIO,
        "class_weights": CLASS_WEIGHTS,
    }

    return (
        pipeline,
        metadata,
        training_info,
    )


def evaluate_scenario_model(
    model_name: str,
    baseline_model_dir: Path,
    scenario: str,
    features: list,
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    target_col: str,
):
    """Train dan evaluasi satu model pada satu scenario."""
    (
        model,
        baseline_metadata,
        training_info,
    ) = train_scenario_model(
        model_name=model_name,
        baseline_model_dir=baseline_model_dir,
        features=features,
        df_train=df_train,
        target_col=target_col,
    )

    # Gunakan feature Top-K yang sama pada test set agar input evaluasi
    # memiliki struktur fitur yang sama dengan data saat training.
    X_test = df_test[features]

    # Simpan label ESI sebenarnya dari test set sebagai pembanding prediksi model.
    y_true = df_test[
        target_col
    ].astype(int).to_numpy()

    # Model menghasilkan prediksi kelas untuk setiap pasien pada test set.
    raw_predictions = model.predict(
        X_test
    )

    # Kembalikan hasil prediksi ke label ESI 1-5 agar dapat dibandingkan
    # langsung dengan y_true dan digunakan pada perhitungan metrik.
    y_pred = decode_scenario_predictions(
        raw_predictions,
        model_name,
        baseline_metadata,
    )

    # Ambil probabilitas setiap kelas dan susun kembali ke urutan ESI 1-5.
    # Matriks probabilitas ini digunakan untuk menghitung AUROC.
    probabilities = build_probability_matrix(
        model,
        X_test,
        model_name,
        baseline_metadata,
    )

    # Bandingkan y_true dan y_pred untuk mendapatkan metrik utama performa klasifikasi.
    metrics = calculate_standard_metrics(
        y_true,
        y_pred,
        probabilities,
    )

    # Hitung kesalahan triase berdasarkan selisih antara ESI aktual dan prediksi,
    # sehingga kesalahan under-triage dan over-triage dapat dianalisis terpisah.
    triage_errors = calculate_triage_errors(
        y_true,
        y_pred,
    )

    return {
        "scenario": scenario,
        "model": model_name,
        "test_rows": int(
            len(df_test)
        ),
        "target": target_col,
        "labels": ESI_LABELS,
        "features": features,
        "metrics": metrics,
        "triage_errors": triage_errors,
        "training": training_info,
        "baseline_model_reference": str(
            baseline_model_dir
        ),
    }, model


def save_json(
    data: dict,
    output_path: Path,
):
    """Menyimpan dictionary sebagai JSON."""
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )


def save_scenario_model(
    model,
    result: dict,
    scenario: str,
    model_name: str,
    output_model_root: Path,
):
    """Menyimpan model eksperimen dan metadata-nya."""
    model_dir = (
        output_model_root
        / scenario
        / model_name
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        model_dir
        / "model.joblib"
    )

    metadata_path = (
        model_dir
        / "metadata.json"
    )

    # Simpan pipeline lengkap, termasuk preprocessing dan estimator.
    joblib.dump(
        model,
        model_path,
    )

    metadata = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "script": "03_top_k.py",
        "scenario": scenario,
        "model": model_name,
        "target": {
            "name": result["target"],
            "classes": ESI_LABELS,
        },
        "feature_policy": {
            "selected_feature_count": len(
                result["features"]
            ),
            "selected_features": result[
                "features"
            ],
        },
        "training": result[
            "training"
        ],
        "baseline_model_reference": result[
            "baseline_model_reference"
        ],
        "evaluation_policy": {
            "test_dataset": "dataset/test.csv",
            "threshold_esi5": False,
            "smote": False,
            "oversampling": False,
        },
        "outputs": {
            "model_path": str(
                model_path
            ),
            "metrics_path": str(
                Path("analysis_results")
                / scenario
                / model_name
                / "metrics.json"
            ),
        },
    }

    save_json(
        metadata,
        metadata_path,
    )

    return model_path, metadata_path


def save_scenario_result(
    result: dict,
    output_dir: Path,
):
    """Menyimpan metrics.json."""
    output_path = (
        output_dir
        / result["scenario"]
        / result["model"]
        / "metrics.json"
    )

    save_json(
        result,
        output_path,
    )

    return output_path


def save_feature_selection(
    scenario: str,
    details: dict,
    output_dir: Path,
):
    """Menyimpan feature selection."""
    output_path = (
        output_dir
        / scenario
        / "feature_selection.json"
    )

    save_json(
        details,
        output_path,
    )

    return output_path


def print_result(result: dict):
    """Menampilkan ringkasan hasil."""
    metrics = result["metrics"]
    errors = result["triage_errors"]

    print("\n" + "=" * 70)
    print(
        f" ANALYSIS: "
        f"{result['scenario'].upper()} - "
        f"{result['model'].upper()}"
    )
    print("=" * 70)

    print(
        f"Rows evaluated      : "
        f"{result['test_rows']}"
    )

    print(
        f"Feature count       : "
        f"{len(result['features'])}"
    )

    print(
        f"Accuracy            : "
        f"{float(metrics['accuracy']):.4f}"
    )

    print(
        f"Balanced Accuracy   : "
        f"{float(metrics['balanced_accuracy']):.4f}"
    )

    print(
        f"Precision (Macro)   : "
        f"{float(metrics['precision_macro']):.4f}"
    )

    print(
        f"Recall (Macro)      : "
        f"{float(metrics['recall_macro']):.4f}"
    )

    print(
        f"F1-Score (Macro)    : "
        f"{float(metrics['f1_macro']):.4f}"
    )

    print(
        f"AUROC (OvR, Macro)  : "
        f"{float(metrics['auroc_ovr_macro']):.4f}"
    )

    print(
        f"Undertriage         : "
        f"{errors['undertriage']['count']} "
        f"({errors['undertriage']['rate']:.4f})"
    )

    print(
        f"Overtriage          : "
        f"{errors['overtriage']['count']} "
        f"({errors['overtriage']['rate']:.4f})"
    )

    print("-" * 70)
    print("Confusion Matrix:")

    print(
        np.array(
            metrics[
                "confusion_matrix"
            ]
        )
    )

    print("=" * 70)


def parse_args():
    """Membaca argument command line."""
    parser = argparse.ArgumentParser(
        description="Menjalankan eksperimen Top-K Chief Complaint untuk klasifikasi ESI."
    )
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH, help="Path train CSV (default: dataset/train.csv).")
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH, help="Path test CSV (default: dataset/test.csv).")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Folder baseline dan output model (default: model/).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Folder hasil eksperimen (default: analysis_results/).")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Jumlah CC untuk Top-K (default: 20).")
    return parser.parse_args()


def main():
    """Menjalankan eksperimen Top-K."""
    args = parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k harus lebih besar dari 0.")

    print("Loading train dataset...")
    df_train = load_dataframe(args.train_path)
    print(f"Train dataset loaded: {len(df_train)} rows")
    print("Loading test dataset...")
    df_test = load_dataframe(args.test_path)
    print(f"Test dataset loaded: {len(df_test)} rows")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Ambil metadata baseline agar target dan konfigurasi eksperimen tetap konsisten dengan model 01.
    first_model_dir = args.model_dir / CLASS_WEIGHT_SCENARIO / MODEL_NAMES[0]
    _, first_metadata = load_model_and_metadata(first_model_dir)
    target_col, labels, _ = get_target_and_base_features(first_metadata)
    if labels != ESI_LABELS:
        raise ValueError(
            f"Target classes metadata tidak sesuai dengan ESI 1-5: {labels}"
        )
    validate_basic_columns(df_train, df_test, target_col)
    df_train = prepare_target(df_train, target_col)
    df_test = prepare_target(df_test, target_col)

    print("\n" + "#" * 70)
    print("EXPERIMENT: TOP-K CC")
    print("#" * 70)

    # Feature selection hanya menggunakan training data.
    age_feature = find_age_feature(df_train.columns)
    sex_feature = find_sex_feature(df_train.columns)
    explicit_cc = get_explicit_cc_features(df_train.columns)
    if age_feature is None:
        raise ValueError("Kolom umur tidak ditemukan. Gunakan 'age' atau 'in_years'.")
    base_features = [age_feature]
    if sex_feature is not None:
        base_features.append(sex_feature)

    # Hitung frekuensi setiap CC hanya dari training set, kemudian pilih K CC
    # dengan frekuensi tertinggi. Pemilihan fitur dilakukan sebelum training
    # agar test set tetap digunakan hanya untuk evaluasi akhir.
    selected_cc, frequencies = select_top_k_cc(
        df_train,
        explicit_cc,
        args.top_k,
    )

    # Gabungkan fitur dasar (umur dan jenis kelamin jika tersedia) dengan CC Top-K
    # untuk membentuk feature set yang akan digunakan oleh ketiga model.
    raw_features = base_features + selected_cc
    feature_details = {
        "scenario": "top_k",
        "k": int(args.top_k),
        "age_feature": age_feature,
        "sex_feature": sex_feature,
        "selected_cc": selected_cc,
        "selected_cc_count": len(selected_cc),
        "cc_frequency": frequencies,
        "excluded_cc": "cc_other",
        "selected_features_before_cleaning": raw_features,
    }

    missing_train = [f for f in raw_features if f not in df_train.columns]
    missing_test = [f for f in raw_features if f not in df_test.columns]
    if missing_train or missing_test:
        raise ValueError("Feature Top-K tidak lengkap. " f"Missing train={missing_train}, missing test={missing_test}")

    cleaned_train, cleaned_test, features, dropped_columns = clean_scenario_features(df_train, df_test, raw_features)
    feature_details["selected_features"] = features
    feature_details["dropped_all_nan_columns"] = dropped_columns
    feature_path = save_feature_selection("top_k", feature_details, args.output_dir)
    print(f"Selected features : {len(features)}")
    print(f"Feature selection saved: {feature_path}")

    failed_models = []
    # Ketiga model menggunakan feature set Top-K yang sama.
    for model_name in MODEL_NAMES:
        baseline_model_dir = args.model_dir / CLASS_WEIGHT_SCENARIO / model_name
        try:
            print("\n" + "-" * 70)
            print(f"Running top_k - {model_name}")
            print("-" * 70)
            result, scenario_model = evaluate_scenario_model(
                model_name=model_name, baseline_model_dir=baseline_model_dir,
                scenario="top_k", features=features,
                df_train=cleaned_train, df_test=cleaned_test, target_col=target_col,
            )
            metrics_path = save_scenario_result(result, args.output_dir)
            model_path, metadata_path = save_scenario_model(
                model=scenario_model, result=result, scenario="top_k",
                model_name=model_name, output_model_root=args.model_dir,
            )
            print_result(result)
            print(f"Metrics saved : {metrics_path}")
            print(f"Model saved   : {model_path}")
            print(f"Metadata saved: {metadata_path}")
        except Exception as exc:
            failed_models.append((model_name, str(exc)))
            print(f"[ERROR] top_k/{model_name}: {exc}")

    if failed_models:
        print("\nErrors in Top-K scenario:")
        for model_name, error in failed_models:
            print(f"- {model_name}: {error}")
        raise RuntimeError("Satu atau lebih model Top-K gagal diproses.")

    print("\n" + "=" * 70)
    print("03 — TOP-K EXPERIMENT SELESAI")
    print("=" * 70)
    print("Top-K model, metadata, feature selection, dan metrics tersimpan.")


if __name__ == "__main__":
    main()
