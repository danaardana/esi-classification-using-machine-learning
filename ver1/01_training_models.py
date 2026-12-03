#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
01_training_model.py

Melatih tiga model klasifikasi ESI:
    1. Logistic Regression
    2. Random Forest
    3. XGBoost

Input:
    dataset/train.csv

Output:
    model/
    ├── logistic_regression/
    │   ├── model.joblib
    │   └── metadata.json
    ├── random_forest/
    │   ├── model.joblib
    │   └── metadata.json
    └── xgboost/
        ├── model.joblib
        └── metadata.json

Feature policy:
    - Demographic: gender / sex
    - Age: age / in_years
    - Chief Complaint: seluruh fitur cc_*
    - Target: esi (kelas 1–5)

Catatan metodologi:
    - train.csv adalah hasil 80% stratified split dari 00_split_dataset.py.
    - test.csv TIDAK dibaca oleh script ini.
    - Tidak ada SMOTE/oversampling.
    - Class weighting digunakan.
    - Preprocessing di-fit hanya pada training data melalui Pipeline.
    - Threshold ESI 5 tidak digunakan.
    - Evaluasi final dilakukan oleh 02_evaluating_model.py.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

RANDOM_STATE = 42
TARGET_COL = "esi"
ESI_CLASSES = [1, 2, 3, 4, 5]

DEFAULT_TRAIN_PATH = Path("dataset/train.csv")
DEFAULT_MODEL_DIR = Path("model")

SUPPORTED_MODELS = [
    "logistic_regression",
    "random_forest",
    "xgboost",
]

# Lima skenario pembobotan:
# - balanced: baseline dengan bobot otomatis berdasarkan distribusi kelas.
# - 1.2–2.0: bobot manual yang menaikkan kontribusi ESI 1 dan ESI 5.
WEIGHT_SCENARIOS = {
    "balanced": None,
    "weight_1.2": {1: 1.2, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.2},
    "weight_1.5": {1: 1.5, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.5},
    "weight_1.7": {1: 1.7, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.7},
    "weight_2.0": {1: 2.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 2.0},
}


def load_training_data(path: Path) -> pd.DataFrame:
    # Pastikan file training tersedia sebelum dibaca.
    if not path.exists():
        raise FileNotFoundError(
            f"Training dataset tidak ditemukan:\n{path.resolve()}\n"
            "Jalankan 00_split_dataset.py terlebih dahulu."
        )

    # Baca train.csv sebagai sumber data untuk seluruh proses training.
    df = pd.read_csv(path)

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Kolom target '{TARGET_COL}' tidak ditemukan di {path}."
        )

    return df


def select_features(df: pd.DataFrame):
    """
    Memilih demographic + age + chief complaint.

    Tidak memasukkan:
        - vital signs
        - arrival information
        - diagnosis
        - laboratory
        - treatment/medication
        - disposition
        - outcome
        - waiting time
    """
    demographic_exact = {"gender", "sex"}
    age_exact = {"age", "in_years"}
    cc_prefix = "cc_"

    exclude_contains = (
        "meds_",
        "medication",
        "drug",
        "lab_",
        "imaging_",
        "radiology",
        "result_",
        "dispo",
        "disposition",
        "admit",
        "discharge",
        "after_",
        "post_",
        "outcome",
        "icd_final",
        "final_diagnosis",
        "wait_minutes",
        "wait_time",
        "ed_los",
        "los_minutes",
    )

    selected = []

    for column in df.columns:
        col = column.lower().strip()

        if col == TARGET_COL:
            continue

        if any(term in col for term in exclude_contains):
            continue

        if (
            col in demographic_exact
            or col in age_exact
            or col.startswith(cc_prefix)
        ):
            selected.append(column)

    return selected


def clean_features(X: pd.DataFrame,):
    """
    Membersihkan hanya kondisi yang tidak dapat diproses.

    Tidak membuang CC berdasarkan frekuensi karena representasi
    Top-K/Common Complaint merupakan bagian eksperimen tersendiri.
    """
    X = X.copy()

    # Nilai tak hingga diubah menjadi missing value agar dapat ditangani imputer.
    X = X.replace([np.inf, -np.inf], np.nan)

    all_nan_columns = [
        column
        for column in X.columns
        if X[column].isna().all()
    ]

    if all_nan_columns:
        X = X.drop(columns=all_nan_columns)

    return X, all_nan_columns


def build_preprocessor(X: pd.DataFrame):
    # Numerik dan kategorikal diproses dengan transformer yang berbeda.
    numeric_columns = X.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    categorical_columns = [
        column
        for column in X.columns
        if column not in numeric_columns
    ]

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

    transformers = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numeric_columns,
            )
        )

    if categorical_columns:
        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    return (
        ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        ),
        numeric_columns,
        categorical_columns,
    )


def build_logistic_regression(class_weights=None):
    # Jika tidak ada bobot manual, gunakan pembobotan otomatis balanced.
    return LogisticRegression(
        max_iter=2000,
        class_weight="balanced" if class_weights is None else class_weights,
        random_state=RANDOM_STATE,
    )


def build_random_forest(class_weights=None):
    # Jika tidak ada bobot manual, gunakan pembobotan otomatis balanced.
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced" if class_weights is None else class_weights,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_xgboost():
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "XGBoost belum terinstall. Jalankan:\n"
            "pip install xgboost"
        ) from exc

    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=len(ESI_CLASSES),
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def save_metadata(
    path: Path,
    *,
    model_name: str,
    model_parameters: dict,
    train_rows: int,
    selected_features: list,
    numeric_features: list,
    categorical_features: list,
    dropped_all_nan: list,
    class_distribution: dict,
    xgb_label_mapping=None,
):
    metadata = {
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "script": "01_training_model.py",

        "dataset": {
            "path": str(DEFAULT_TRAIN_PATH),
            "rows": train_rows,
            "target": TARGET_COL,
        },

        "target": {
            "name": TARGET_COL,
            "classes": ESI_CLASSES,
        },

        "feature_policy": {
            "name": "demographic_age_cc",
            "demographic": [
                "gender",
                "sex",
            ],
            "age": [
                "age",
                "in_years",
            ],
            "chief_complaint_prefix": "cc_",
            "selected_feature_count": len(selected_features),
            "selected_features": selected_features,
        },

        "preprocessing": {
            "numeric": {
                "missing_value": "median",
                "scaling": "StandardScaler",
            },
            "categorical": {
                "missing_value": "most_frequent",
                "encoding": "OneHotEncoder(handle_unknown='ignore')",
            },
            "pipeline_fit_scope": "training_data_only",
        },

        "class_imbalance": {
            "strategy": "class_weighting",
            "smote": False,
            "oversampling": False,
        },

        "model": {
            "name": model_name,
            "parameters": model_parameters,
        },

        "training": {
            "random_state": RANDOM_STATE,
            "train_rows": train_rows,
            "numeric_feature_count": len(numeric_features),
            "categorical_feature_count": len(categorical_features),
            "dropped_all_nan_columns": dropped_all_nan,
            "class_distribution": class_distribution,
        },

        "evaluation_policy": {
            "test_dataset": "dataset/test.csv",
            "evaluated_by": "02_evaluating_model.py",
            "threshold_esi5": False,
        },

        "xgb_label_mapping": xgb_label_mapping,
    }

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
        )


def train_one_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    numeric_features: list,
    categorical_features: list,
    all_nan_columns: list,
    train_rows: int,
    output_dir: Path,
    weight_scenario_name: str,
    class_weights: dict | None,
):
    print("\n" + "=" * 70)
    print(f"TRAINING: {model_name.upper()}")
    print("=" * 70)

    # Bangun preprocessing untuk digabungkan dengan model dalam Pipeline.
    preprocessor, _, _ = build_preprocessor(X)

    xgb_label_mapping = None

    if model_name == "logistic_regression":
        # Terapkan bobot kelas sesuai skenario pada estimator LR.
        model = build_logistic_regression(class_weights)

        model_parameters = {
            "max_iter": 2000,
            # Baseline memakai balanced; skenario lain memakai bobot manual.
            "class_weight": "balanced" if class_weights is None else class_weights,
            "random_state": RANDOM_STATE,
        }

        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )

        # Fit LR/RF menggunakan bobot kelas yang sudah ditentukan oleh skenario.
        pipeline.fit(X, y)

    elif model_name == "random_forest":
        # Terapkan bobot kelas sesuai skenario pada estimator RF.
        model = build_random_forest(class_weights)

        model_parameters = {
            "n_estimators": 200,
            # Baseline memakai balanced; skenario lain memakai bobot manual.
            "class_weight": "balanced" if class_weights is None else class_weights,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }

        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X, y)

    elif model_name == "xgboost":
        model = build_xgboost()

        # XGBoost multiclass menggunakan label 0..4.
        label_to_encoded = {
            esi: index
            for index, esi in enumerate(ESI_CLASSES)
        }

        y_encoded = y.map(label_to_encoded)

        if y_encoded.isna().any():
            raise ValueError(
                "Ditemukan label ESI yang tidak dapat di-encode."
            )

        y_encoded = y_encoded.astype(int)

        # Class weighting untuk multiclass diberikan sebagai sample weight.
        # Baseline memakai balanced; skenario manual memetakan bobot dari label ESI asli.
        if class_weights is None:
            sample_weights = compute_sample_weight(
                class_weight="balanced",
                y=y_encoded,
            )
        else:
            sample_weights = np.array(
                [class_weights[int(label)] for label in y.to_numpy()],
                dtype=float,
            )

        xgb_label_mapping = {
            str(encoded): int(original)
            for original, encoded in label_to_encoded.items()
        }

        model_parameters = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.1,
            "objective": "multi:softprob",
            "num_class": len(ESI_CLASSES),
            "eval_metric": "mlogloss",
            "random_state": RANDOM_STATE,
            "class_weighting": (
                "balanced_sample_weight"
                if class_weights is None
                else "manual_sample_weight"
            ),
            "weight_scenario": weight_scenario_name,
            "class_weights": (
                "balanced"
                if class_weights is None
                else class_weights
            ),
        }

        pipeline = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", model),
            ]
        )

        # Teruskan sample weight ke estimator XGBoost di dalam Pipeline.
        pipeline.fit(
            X,
            y_encoded,
            model__sample_weight=sample_weights,
        )

    else:
        raise ValueError(
            f"Model tidak dikenal: {model_name}"
        )

    # Setiap kombinasi skenario dan model disimpan pada folder terpisah
    # agar hasil training tidak saling menimpa.
    model_dir = output_dir
    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = model_dir / "model.joblib"
    metadata_path = model_dir / "metadata.json"

    # Simpan pipeline lengkap agar preprocessing dan model fit dapat digunakan kembali.
    joblib.dump(
        pipeline,
        model_path,
    )

    class_distribution = (
        y.value_counts()
        .reindex(ESI_CLASSES, fill_value=0)
        .astype(int)
        .to_dict()
    )

    # Metadata menyimpan skenario bobot agar hasil evaluasi dapat ditelusuri.
    model_parameters["weight_scenario"] = weight_scenario_name
    if class_weights is None:
        model_parameters["class_weights"] = "balanced"
    else:
        model_parameters["class_weights"] = {
            str(key): float(value)
            for key, value in class_weights.items()
        }

    save_metadata(
        metadata_path,
        model_name=model_name,
        model_parameters=model_parameters,
        train_rows=train_rows,
        selected_features=X.columns.tolist(),
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        dropped_all_nan=all_nan_columns,
        class_distribution={
            str(key): int(value)
            for key, value in class_distribution.items()
        },
        xgb_label_mapping=xgb_label_mapping,
    )

    print(f"[OK] Model    : {model_path}")
    print(f"[OK] Metadata : {metadata_path}")
    print(f"[OK] Features : {len(X.columns)}")
    print(f"[OK] Rows     : {len(X):,}")


def main():
    # Alur utama: load data → validasi target → seleksi/cleaning fitur
    # → training 3 model pada 5 skenario pembobotan.
    train_path = DEFAULT_TRAIN_PATH
    output_dir = DEFAULT_MODEL_DIR

    print("=" * 70)
    print("01 — TRAINING MODEL")
    print("=" * 70)
    print(f"[CONFIG] Training data : {train_path}")
    print(f"[CONFIG] Model output  : {output_dir}")
    print(f"[CONFIG] Target        : {TARGET_COL}")
    print(f"[CONFIG] ESI classes   : {ESI_CLASSES}")
    print(f"[CONFIG] Random state  : {RANDOM_STATE}")
    print()

    # ------------------------------------------------------------
    # 1. LOAD TRAINING DATA
    # ------------------------------------------------------------

    df = load_training_data(train_path)

    print(f"[INFO] Training rows : {len(df):,}")
    print(f"[INFO] Total columns : {len(df.columns):,}")

    # ------------------------------------------------------------
    # 2. TARGET
    # ------------------------------------------------------------

    df[TARGET_COL] = pd.to_numeric(
        df[TARGET_COL],
        errors="coerce",
    )

    df = df[
        df[TARGET_COL].isin(ESI_CLASSES)
    ].copy()

    if df.empty:
        raise ValueError(
            "Tidak ada baris training dengan ESI valid 1–5."
        )

    y = df[TARGET_COL].astype(int)

    # ------------------------------------------------------------
    # 3. FEATURE SELECTION
    # ------------------------------------------------------------

    # Tentukan fitur input sesuai kebijakan seleksi fitur.
    selected_features = select_features(df)

    if not selected_features:
        raise ValueError(
            "Tidak ada fitur demographic + age + cc_* yang ditemukan."
        )

    X = df[selected_features].copy()

    # ------------------------------------------------------------
    # 4. BASIC CLEANING
    # ------------------------------------------------------------

    # Bersihkan nilai tidak valid dan buang kolom yang seluruhnya missing.
    X, all_nan_columns = clean_features(X)

    if X.shape[1] == 0:
        raise ValueError(
            "Tidak ada fitur tersisa setelah cleaning."
        )

    selected_features = X.columns.tolist()

    numeric_features = X.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    categorical_features = [
        column
        for column in X.columns
        if column not in numeric_features
    ]

    # ------------------------------------------------------------
    # 5. REPORT
    # ------------------------------------------------------------

    print("\n[INFO] Feature policy: demographic + age + CC")
    print(f"[INFO] Selected features : {len(selected_features)}")
    print(f"[INFO] Numeric features  : {len(numeric_features)}")
    print(f"[INFO] Categorical       : {len(categorical_features)}")

    print("\n[INFO] ESI distribution:")
    print(
        y.value_counts()
        .reindex(ESI_CLASSES, fill_value=0)
        .to_string()
    )

    if all_nan_columns:
        print(
            f"\n[INFO] All-NaN columns dropped: "
            f"{len(all_nan_columns)}"
        )

    # ------------------------------------------------------------
    # 6. TRAIN ALL MODELS
    # ------------------------------------------------------------

    # Latih 3 model pada 5 skenario bobot = 15 konfigurasi model.
    for weight_scenario_name, class_weights in WEIGHT_SCENARIOS.items():
        for model_name in SUPPORTED_MODELS:
            # Pisahkan output berdasarkan skenario lalu jenis model.
            model_output_dir = (
                output_dir / weight_scenario_name / model_name
            )

            print(
                f"\n[SCENARIO] {weight_scenario_name} | "
                f"[MODEL] {model_name}"
            )

            train_one_model(
                model_name=model_name,
                X=X,
                y=y,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                all_nan_columns=all_nan_columns,
                train_rows=len(df),
                output_dir=model_output_dir,
                weight_scenario_name=weight_scenario_name,
                class_weights=class_weights,
            )

    # ------------------------------------------------------------
    # 7. FINAL SUMMARY
    # ------------------------------------------------------------

    print("\n" + "=" * 70)
    print("01 — TRAINING SELESAI")
    print("=" * 70)
    print("Model yang dibuat:")
    print("  - 5 skenario bobot × 3 model = 15 konfigurasi")
    print(f"  - Output root: {output_dir}")
    print()


if __name__ == "__main__":
    main()
