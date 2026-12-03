#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
03_analysis.py

Menganalisis dan membandingkan tiga representasi Chief Complaint (CC):

    1. All CC
       Seluruh fitur cc_* yang digunakan pada model baseline dari
       01_training_model.py.

    2. Top-K CC
       K Chief Complaint dengan frekuensi tertinggi pada training data.

    3. Common CC
       Chief Complaint dengan occurrence percentage >= rata-rata
       occurrence percentage pada training data.

Setiap representasi dibandingkan menggunakan tiga model:

    1. Logistic Regression
    2. Random Forest
    3. XGBoost

Total kondisi eksperimen:

    All CC    x 3 model
    Top-K CC  x 3 model
    Common CC x 3 model

Catatan metodologi:

    - All CC merupakan baseline dari model yang dibuat oleh
      01_training_model.py dan dievaluasi oleh 02_evaluating_model.py.
    - Top-K dan Common CC merupakan eksperimen feature representation.
    - Feature selection Top-K/Common hanya menggunakan training data.
    - Model Top-K/Common dilatih ulang secara terpisah.
    - Hyperparameter model Top-K/Common diambil dari estimator baseline.
    - Preprocessing di-fit hanya pada training data.
    - Logistic Regression dan Random Forest mempertahankan class_weight='balanced'.
    - XGBoost menggunakan balanced sample_weight, konsisten dengan
      01_training_model.py.
    - Tidak menggunakan SMOTE/oversampling.
    - Tidak menggunakan threshold ESI-5.
    - Test data hanya digunakan untuk evaluasi akhir.
    - Undertriage:
          predicted ESI > actual ESI
    - Overtriage:
          predicted ESI < actual ESI

Output:

    analysis_results/
    ├── all_cc/
    │   └── reference.json
    │
    ├── top_k/
    │   ├── feature_selection.json
    │   ├── logistic_regression/
    │   │   └── metrics.json
    │   ├── random_forest/
    │   │   └── metrics.json
    │   └── xgboost/
    │       └── metrics.json
    │
    ├── common_cc/
    │   ├── feature_selection.json
    │   ├── logistic_regression/
    │   │   └── metrics.json
    │   ├── random_forest/
    │   │   └── metrics.json
    │   └── xgboost/
    │       └── metrics.json
    │
    └── comparison.csv

Model eksperimen:

    model/
    ├── logistic_regression/
    ├── random_forest/
    ├── xgboost/
    │
    ├── top_k/
    │   ├── logistic_regression/
    │   │   ├── model.joblib
    │   │   └── metadata.json
    │   ├── random_forest/
    │   │   ├── model.joblib
    │   │   └── metadata.json
    │   └── xgboost/
    │       ├── model.joblib
    │       └── metadata.json
    │
    └── common_cc/
        ├── logistic_regression/
        │   ├── model.joblib
        │   └── metadata.json
        ├── random_forest/
        │   ├── model.joblib
        │   └── metadata.json
        └── xgboost/
            ├── model.joblib
            └── metadata.json

Contoh:
    python 03_analysis.py
    python 03_analysis.py --top-k 20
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
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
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
DEFAULT_EVALUATION_DIR = Path("evaluation_results")
DEFAULT_OUTPUT_DIR = Path("analysis_results")

MODEL_NAMES = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)

EXPERIMENT_SCENARIOS = (
    "top_k",
    "common_cc",
)

DEFAULT_TOP_K = 20
ESI_LABELS = [1, 2, 3, 4, 5]


def load_dataframe(data_path: Path) -> pd.DataFrame:
    """Memuat dataset CSV."""
    if data_path.suffix.lower() != ".csv":
        raise ValueError(f"Format file tidak didukung: {data_path}")

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {data_path}"
        )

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

    model = joblib.load(model_path)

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
            f"Metadata tidak sesuai schema 01_training_model.py: {exc}"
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

    ranked = sorted(
        frequencies.items(),
        key=lambda item: (-item[1], item[0]),
    )

    selected = [
        feature
        for feature, _ in ranked[:k]
    ]

    return selected, frequencies


def select_common_cc(
    dataframe: pd.DataFrame,
    cc_features: list,
):
    """
    Memilih Common CC berdasarkan occurrence percentage.

    P(ci) = f(ci) / N * 100
    T = mean(P(ci))
    Common CC = P(ci) >= T
    """
    frequencies = calculate_cc_frequency(
        dataframe,
        cc_features,
    )

    total_rows = len(dataframe)

    if total_rows == 0:
        raise ValueError("Jumlah baris training adalah 0.")

    percentages = {
        feature: (frequency / total_rows) * 100.0
        for feature, frequency in frequencies.items()
    }

    threshold = float(
        np.mean(list(percentages.values()))
    )

    selected = sorted(
        feature
        for feature, percentage in percentages.items()
        if percentage >= threshold
    )

    return (
        selected,
        frequencies,
        percentages,
        threshold,
    )


def get_scenario_features(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    scenario: str,
    top_k: int,
):
    """Menentukan feature set untuk Top-K atau Common CC."""
    age_feature = find_age_feature(df_train.columns)
    sex_feature = find_sex_feature(df_train.columns)
    explicit_cc = get_explicit_cc_features(df_train.columns)

    if age_feature is None:
        raise ValueError(
            "Kolom umur tidak ditemukan. Gunakan 'age' atau 'in_years'."
        )

    base_features = [age_feature]

    if sex_feature is not None:
        base_features.append(sex_feature)

    if scenario == "top_k":
        selected_cc, frequencies = select_top_k_cc(
            df_train,
            explicit_cc,
            top_k,
        )

        details = {
            "scenario": "top_k",
            "k": int(top_k),
            "age_feature": age_feature,
            "sex_feature": sex_feature,
            "selected_cc": selected_cc,
            "selected_cc_count": len(selected_cc),
            "cc_frequency": frequencies,
            "excluded_cc": "cc_other",
        }

    elif scenario == "common_cc":
        (
            selected_cc,
            frequencies,
            percentages,
            threshold,
        ) = select_common_cc(
            df_train,
            explicit_cc,
        )

        details = {
            "scenario": "common_cc",
            "age_feature": age_feature,
            "sex_feature": sex_feature,
            "selected_cc": selected_cc,
            "selected_cc_count": len(selected_cc),
            "cc_frequency": frequencies,
            "cc_occurrence_percentage": percentages,
            "threshold_percentage": threshold,
            "excluded_cc": "cc_other",
        }

    else:
        raise ValueError(
            f"Skenario tidak dikenal: {scenario}"
        )

    features = base_features + details["selected_cc"]

    missing_train = [
        feature
        for feature in features
        if feature not in df_train.columns
    ]

    missing_test = [
        feature
        for feature in features
        if feature not in df_test.columns
    ]

    if missing_train or missing_test:
        raise ValueError(
            "Feature skenario tidak lengkap. "
            f"Missing train={missing_train}, "
            f"missing test={missing_test}"
        )

    details["selected_features_before_cleaning"] = features

    return features, details


def extract_estimator(model, model_name: str):
    """
    Mengambil estimator terakhir dari baseline model.

    Hyperparameter estimator kemudian dipertahankan melalui clone().
    """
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
        "Pastikan model.joblib berasal dari 01_training_model.py."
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
        class_weight='balanced' sudah menjadi parameter estimator baseline.

    XGBoost:
        balanced sample_weight dihitung ulang dari y training scenario.
        Ini diperlukan karena sample_weight adalah parameter saat fit,
        bukan parameter estimator yang dipertahankan oleh clone().
    """
    base_model, metadata = load_model_and_metadata(
        baseline_model_dir
    )

    base_estimator = extract_estimator(
        base_model,
        model_name,
    )

    estimator = clone(
        base_estimator
    )

    (
        preprocessor,
        numeric_features,
        categorical_features,
    ) = build_preprocessor(features)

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

    X_train = df_train[features]
    y_train = prepare_training_target(
        df_train[target_col].to_numpy(),
        model_name,
    )

    if model_name == "xgboost":
        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train,
        )

        pipeline.fit(
            X_train,
            y_train,
            model__sample_weight=sample_weights,
        )
    else:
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
        "xgb_balanced_sample_weight": (
            model_name == "xgboost"
        ),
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

    X_test = df_test[features]

    y_true = df_test[
        target_col
    ].astype(int).to_numpy()

    raw_predictions = model.predict(
        X_test
    )

    y_pred = decode_scenario_predictions(
        raw_predictions,
        model_name,
        baseline_metadata,
    )

    probabilities = build_probability_matrix(
        model,
        X_test,
        model_name,
        baseline_metadata,
    )

    metrics = calculate_standard_metrics(
        y_true,
        y_pred,
        probabilities,
    )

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

    joblib.dump(
        model,
        model_path,
    )

    metadata = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "script": "03_analysis.py",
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


def extract_metric_value(
    metrics: dict,
    key: str,
):
    """
    Mengambil nilai metric dari beberapa kemungkinan schema
    metrics.json baseline.
    """
    if key in metrics:
        return metrics[key]

    nested = metrics.get("metrics")

    if isinstance(nested, dict) and key in nested:
        return nested[key]

    aliases = {
        "auroc_ovr_macro": (
            "auroc_macro",
            "macro_auroc",
            "auroc",
        ),
        "precision_macro": (
            "macro_precision",
            "precision",
        ),
        "recall_macro": (
            "macro_recall",
            "recall",
        ),
        "f1_macro": (
            "macro_f1",
            "f1",
        ),
    }

    for alias in aliases.get(key, ()):
        if alias in metrics:
            return metrics[alias]

        if (
            isinstance(nested, dict)
            and alias in nested
        ):
            return nested[alias]

    return np.nan


def extract_baseline_triage(
    metrics: dict,
):
    """
    Mengambil undertriage/overtriage baseline jika tersedia.

    02_evaluating_model.py tidak wajib menghasilkan triage analysis,
    sehingga nilai akan menjadi NaN jika memang belum tersedia.
    """
    triage = metrics.get(
        "triage_errors"
    )

    if not isinstance(triage, dict):
        return {
            "undertriage_count": np.nan,
            "undertriage_rate": np.nan,
            "overtriage_count": np.nan,
            "overtriage_rate": np.nan,
        }

    under = triage.get(
        "undertriage",
        {},
    )

    over = triage.get(
        "overtriage",
        {},
    )

    return {
        "undertriage_count": under.get(
            "count",
            np.nan,
        ),
        "undertriage_rate": under.get(
            "rate",
            np.nan,
        ),
        "overtriage_count": over.get(
            "count",
            np.nan,
        ),
        "overtriage_rate": over.get(
            "rate",
            np.nan,
        ),
    }


def load_all_cc_baseline_results(
    evaluation_dir: Path,
    model_dir: Path,
    output_dir: Path,
):
    """
    Mengambil hasil All CC dari 02_evaluating_model.py.

    All CC tidak dilatih ulang di 03 karena model baseline sudah
    dilatih oleh 01_training_model.py menggunakan seluruh fitur cc_*.
    """
    results = []

    first_model_dir = (
        model_dir
        / MODEL_NAMES[0]
    )

    _, metadata = load_model_and_metadata(
        first_model_dir
    )

    target_col, labels, selected_features = (
        get_target_and_base_features(
            metadata
        )
    )

    for model_name in MODEL_NAMES:
        metrics_path = (
            evaluation_dir
            / model_name
            / "metrics.json"
        )

        if not metrics_path.exists():
            raise FileNotFoundError(
                "Hasil evaluasi baseline All CC tidak ditemukan: "
                f"{metrics_path}. Jalankan "
                "02_evaluating_model.py terlebih dahulu."
            )

        with metrics_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            metrics_data = json.load(
                file
            )

        model_metadata = load_model_and_metadata(
            model_dir / model_name
        )[1]

        baseline_features = model_metadata[
            "feature_policy"
        ][
            "selected_features"
        ]

        triage = extract_baseline_triage(
            metrics_data
        )

        result = {
            "scenario": "all_cc",
            "model": model_name,
            "test_rows": metrics_data.get(
                "test_rows",
                metrics_data.get(
                    "rows_evaluated",
                    np.nan,
                ),
            ),
            "target": target_col,
            "labels": labels,
            "features": baseline_features,
            "metrics": {
                "accuracy": extract_metric_value(
                    metrics_data,
                    "accuracy",
                ),
                "balanced_accuracy": extract_metric_value(
                    metrics_data,
                    "balanced_accuracy",
                ),
                "precision_macro": extract_metric_value(
                    metrics_data,
                    "precision_macro",
                ),
                "recall_macro": extract_metric_value(
                    metrics_data,
                    "recall_macro",
                ),
                "f1_macro": extract_metric_value(
                    metrics_data,
                    "f1_macro",
                ),
                "auroc_ovr_macro": extract_metric_value(
                    metrics_data,
                    "auroc_ovr_macro",
                ),
            },
            "triage_errors": triage,
            "baseline_model_reference": str(
                model_dir / model_name
            ),
            "source": "02_evaluating_model.py",
        }

        reference_path = (
            output_dir
            / "all_cc"
            / "reference.json"
        )

        save_json(
            {
                "scenario": "all_cc",
                "model": model_name,
                "source": "02_evaluating_model.py",
                "model_path": str(
                    model_dir / model_name / "model.joblib"
                ),
                "metrics_path": str(
                    metrics_path
                ),
                "target": target_col,
                "feature_count": len(
                    baseline_features
                ),
                "features": baseline_features,
            },
            reference_path,
        )

        results.append(
            result
        )

    return results


def save_comparison(
    results: list,
    output_dir: Path,
):
    """Menyimpan perbandingan 3 representasi x 3 model."""
    rows = []

    scenario_order = {
        "all_cc": 0,
        "top_k": 1,
        "common_cc": 2,
    }

    model_order = {
        name: index
        for index, name in enumerate(
            MODEL_NAMES
        )
    }

    for result in results:
        metrics = result["metrics"]
        errors = result["triage_errors"]

        rows.append(
            {
                "scenario": result[
                    "scenario"
                ],
                "model": result[
                    "model"
                ],
                "test_rows": result[
                    "test_rows"
                ],
                "feature_count": len(
                    result[
                        "features"
                    ]
                ),
                "accuracy": metrics[
                    "accuracy"
                ],
                "balanced_accuracy": metrics[
                    "balanced_accuracy"
                ],
                "precision_macro": metrics[
                    "precision_macro"
                ],
                "recall_macro": metrics[
                    "recall_macro"
                ],
                "f1_macro": metrics[
                    "f1_macro"
                ],
                "auroc_ovr_macro": metrics[
                    "auroc_ovr_macro"
                ],
                "undertriage_count": errors[
                    "undertriage_count"
                ] if "undertriage_count" in errors
                else errors.get(
                    "undertriage",
                    {},
                ).get(
                    "count",
                    np.nan,
                ),
                "undertriage_rate": errors[
                    "undertriage_rate"
                ] if "undertriage_rate" in errors
                else errors.get(
                    "undertriage",
                    {},
                ).get(
                    "rate",
                    np.nan,
                ),
                "overtriage_count": errors[
                    "overtriage_count"
                ] if "overtriage_count" in errors
                else errors.get(
                    "overtriage",
                    {},
                ).get(
                    "count",
                    np.nan,
                ),
                "overtriage_rate": errors[
                    "overtriage_rate"
                ] if "overtriage_rate" in errors
                else errors.get(
                    "overtriage",
                    {},
                ).get(
                    "rate",
                    np.nan,
                ),
            }
        )

    comparison = pd.DataFrame(
        rows
    )

    comparison["_scenario_order"] = (
        comparison["scenario"]
        .map(scenario_order)
    )

    comparison["_model_order"] = (
        comparison["model"]
        .map(model_order)
    )

    comparison = (
        comparison
        .sort_values(
            [
                "_scenario_order",
                "_model_order",
            ]
        )
        .drop(
            columns=[
                "_scenario_order",
                "_model_order",
            ]
        )
    )

    output_path = (
        output_dir
        / "comparison.csv"
    )

    comparison.to_csv(
        output_path,
        index=False,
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


def print_baseline_result(result: dict):
    """Menampilkan ringkasan baseline All CC."""
    metrics = result["metrics"]
    errors = result["triage_errors"]

    print("\n" + "=" * 70)
    print(
        f" BASELINE: ALL CC - "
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
        f"{metrics['accuracy']}"
    )

    print(
        f"Balanced Accuracy   : "
        f"{metrics['balanced_accuracy']}"
    )

    print(
        f"Precision (Macro)   : "
        f"{metrics['precision_macro']}"
    )

    print(
        f"Recall (Macro)      : "
        f"{metrics['recall_macro']}"
    )

    print(
        f"F1-Score (Macro)    : "
        f"{metrics['f1_macro']}"
    )

    print(
        f"AUROC (OvR, Macro)  : "
        f"{metrics['auroc_ovr_macro']}"
    )

    print("=" * 70)


def parse_args():
    """Membaca argument command line."""
    parser = argparse.ArgumentParser(
        description=(
            "Membandingkan All CC, Top-K CC, dan "
            "Common CC untuk klasifikasi ESI."
        )
    )

    parser.add_argument(
        "--train-path",
        type=Path,
        default=DEFAULT_TRAIN_PATH,
        help=(
            "Path train CSV "
            "(default: dataset/train.csv)."
        ),
    )

    parser.add_argument(
        "--test-path",
        type=Path,
        default=DEFAULT_TEST_PATH,
        help=(
            "Path test CSV "
            "(default: dataset/test.csv)."
        ),
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=(
            "Folder baseline model hasil "
            "01_training_model.py."
        ),
    )

    parser.add_argument(
        "--evaluation-dir",
        type=Path,
        default=DEFAULT_EVALUATION_DIR,
        help=(
            "Folder hasil 02_evaluating_model.py "
            "(default: evaluation_results/)."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=(
            "Folder hasil analisis "
            "(default: analysis_results/)."
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=(
            "Jumlah CC untuk Top-K "
            "(default: 20)."
        ),
    )

    return parser.parse_args()


def main():
    """Menjalankan seluruh eksperimen."""
    args = parse_args()

    if args.top_k <= 0:
        raise ValueError(
            "--top-k harus lebih besar dari 0."
        )

    print(
        "Loading train dataset..."
    )

    df_train = load_dataframe(
        args.train_path
    )

    print(
        f"Train dataset loaded: "
        f"{len(df_train)} rows"
    )

    print(
        "Loading test dataset..."
    )

    df_test = load_dataframe(
        args.test_path
    )

    print(
        f"Test dataset loaded: "
        f"{len(df_test)} rows"
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------
    # 1. TARGET DAN BASELINE METADATA
    # ------------------------------------------------------------

    first_model_dir = (
        args.model_dir
        / MODEL_NAMES[0]
    )

    _, first_metadata = (
        load_model_and_metadata(
            first_model_dir
        )
    )

    (
        target_col,
        labels,
        baseline_features,
    ) = get_target_and_base_features(
        first_metadata
    )

    if labels != ESI_LABELS:
        raise ValueError(
            "Target classes metadata tidak sesuai "
            f"dengan ESI 1-5: {labels}"
        )

    validate_basic_columns(
        df_train,
        df_test,
        target_col,
    )

    df_train = prepare_target(
        df_train,
        target_col,
    )

    df_test = prepare_target(
        df_test,
        target_col,
    )

    # ------------------------------------------------------------
    # 2. ALL CC = BASELINE
    # ------------------------------------------------------------

    print("\n" + "#" * 70)
    print("BASELINE: ALL CC")
    print("#" * 70)

    all_results = []

    baseline_results = (
        load_all_cc_baseline_results(
            evaluation_dir=args.evaluation_dir,
            model_dir=args.model_dir,
            output_dir=args.output_dir,
        )
    )

    for result in baseline_results:
        print_baseline_result(
            result
        )
        all_results.append(
            result
        )

    # ------------------------------------------------------------
    # 3. TOP-K DAN COMMON CC
    # ------------------------------------------------------------

    for scenario in EXPERIMENT_SCENARIOS:
        print("\n" + "#" * 70)
        print(
            f"EXPERIMENT: "
            f"{scenario.upper()}"
        )
        print("#" * 70)

        (
            raw_features,
            feature_details,
        ) = get_scenario_features(
            df_train,
            df_test,
            scenario,
            args.top_k,
        )

        (
            cleaned_train,
            cleaned_test,
            features,
            dropped_columns,
        ) = clean_scenario_features(
            df_train,
            df_test,
            raw_features,
        )

        feature_details[
            "selected_features"
        ] = features

        feature_details[
            "dropped_all_nan_columns"
        ] = dropped_columns

        feature_path = (
            save_feature_selection(
                scenario,
                feature_details,
                args.output_dir,
            )
        )

        print(
            f"Selected features : "
            f"{len(features)}"
        )

        print(
            f"Feature selection saved: "
            f"{feature_path}"
        )

        failed_models = []

        for model_name in MODEL_NAMES:
            baseline_model_dir = (
                args.model_dir
                / model_name
            )

            try:
                print("\n" + "-" * 70)
                print(
                    f"Running "
                    f"{scenario} - "
                    f"{model_name}"
                )
                print("-" * 70)

                (
                    result,
                    scenario_model,
                ) = evaluate_scenario_model(
                    model_name=model_name,
                    baseline_model_dir=baseline_model_dir,
                    scenario=scenario,
                    features=features,
                    df_train=cleaned_train,
                    df_test=cleaned_test,
                    target_col=target_col,
                )

                metrics_path = (
                    save_scenario_result(
                        result,
                        args.output_dir,
                    )
                )

                (
                    model_path,
                    metadata_path,
                ) = save_scenario_model(
                    model=scenario_model,
                    result=result,
                    scenario=scenario,
                    model_name=model_name,
                    output_model_root=args.model_dir,
                )

                print_result(
                    result
                )

                print(
                    f"Metrics saved : "
                    f"{metrics_path}"
                )

                print(
                    f"Model saved   : "
                    f"{model_path}"
                )

                print(
                    f"Metadata saved: "
                    f"{metadata_path}"
                )

                all_results.append(
                    result
                )

            except Exception as exc:
                failed_models.append(
                    (
                        model_name,
                        str(exc),
                    )
                )

                print(
                    f"[ERROR] "
                    f"{scenario}/"
                    f"{model_name}: "
                    f"{exc}"
                )

        if failed_models:
            print(
                f"\nErrors in scenario "
                f"{scenario}:"
            )

            for (
                model_name,
                error,
            ) in failed_models:
                print(
                    f"- {model_name}: "
                    f"{error}"
                )

    # ------------------------------------------------------------
    # 4. COMPARISON 3 x 3
    # ------------------------------------------------------------

    if not all_results:
        raise RuntimeError(
            "Tidak ada hasil analisis."
        )

    expected_combinations = (
        len(
            MODEL_NAMES
        )
        * (
            1
            + len(
                EXPERIMENT_SCENARIOS
            )
        )
    )

    if len(all_results) != expected_combinations:
        raise RuntimeError(
            "Jumlah hasil eksperimen tidak lengkap. "
            f"Diharapkan {expected_combinations} kombinasi, "
            f"tetapi hanya {len(all_results)} yang berhasil. "
            "Periksa error training/evaluasi di atas."
        )

    comparison_path = save_comparison(
        all_results,
        args.output_dir,
    )

    print("\n" + "=" * 70)
    print("03 — ANALYSIS SELESAI")
    print("=" * 70)

    print(
        f"Comparison saved: "
        f"{comparison_path}"
    )

    print("\nKondisi yang dibandingkan:")

    for scenario in (
        "all_cc",
        "top_k",
        "common_cc",
    ):
        print(
            f"  - {scenario}"
        )

    print(
        "\nTotal kombinasi model: "
        f"{len(all_results)}"
    )

    print(
        "\nModel baseline All CC "
        "tidak dilatih ulang."
    )

    print(
        "Model Top-K dan Common CC "
        "dilatih ulang dan disimpan."
    )


if __name__ == "__main__":
    main()
