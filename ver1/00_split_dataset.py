#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
00_dataset_v00.py

Membagi dataset utama menjadi:
    - dataset/train.csv      : 80%
    - dataset/test.csv       : 20%
    - dataset/discarded.csv  : baris ESI tidak valid

Metodologi:
    - Stratified split berdasarkan target ESI
    - Random state = 42
    - ESI tetap multiclass 1–5
    - Tidak menggunakan SMOTE/oversampling
    - Tidak melakukan feature selection
    - Tidak melakukan imputation/scaling
    - Tidak mempelajari parameter preprocessing dari seluruh dataset

Tahap preprocessing dan feature selection dilakukan pada
01_training_model.py setelah dataset training/testing terpisah.

Contoh:
    python 00_dataset_v00.py --data-path 5v_cleandf.rdata
"""

import argparse
from pathlib import Path

import pandas as pd
import pyreadr
from sklearn.model_selection import train_test_split


TARGET_COL = "esi"
ESI_CLASSES = [1, 2, 3, 4, 5]
TRAIN_SIZE = 0.80
TEST_SIZE = 0.20
RANDOM_STATE = 42


def load_dataframe(data_path: str) -> pd.DataFrame:
    """Load DataFrame dari file RData."""

    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {path.resolve()}"
        )

    if path.suffix.lower() not in {".rdata", ".rda"}:
        raise ValueError(
            "Script ini hanya mendukung file RData (.rdata/.rda)."
        )

    result = pyreadr.read_r(str(path))

    if not result:
        raise ValueError(
            f"Tidak ada object yang dapat dibaca dari: {path.resolve()}"
        )

    for object_name, obj in result.items():
        if isinstance(obj, pd.DataFrame):
            print(f"[INFO] R object digunakan: {object_name}")
            return obj

    raise ValueError(
        f"Tidak ditemukan DataFrame pada file RData: {path.resolve()}"
    )


def validate_target(
    df: pd.DataFrame,
):
    """
    Memisahkan data valid ESI 1–5 dan data yang dibuang.

    Returns:
        valid_df, discarded_df
    """

    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Kolom target '{TARGET_COL}' tidak ditemukan dalam dataset."
        )

    work = df.copy()

    original_esi = work[TARGET_COL].copy()

    numeric_esi = pd.to_numeric(
        work[TARGET_COL],
        errors="coerce",
    )

    missing_or_invalid = numeric_esi.isna()

    outside_range = (
        numeric_esi.notna()
        & ~numeric_esi.isin(ESI_CLASSES)
    )

    discarded_mask = (
        missing_or_invalid
        | outside_range
    )

    valid_df = work.loc[
        ~discarded_mask
    ].copy()

    discarded_df = work.loc[
        discarded_mask
    ].copy()

    # Data valid untuk training/testing.
    valid_df[TARGET_COL] = numeric_esi.loc[
        valid_df.index
    ].astype(int)

    # Data yang tidak digunakan disimpan untuk audit.
    discarded_df["discard_reason"] = ""

    discarded_df.loc[
        missing_or_invalid.loc[discarded_df.index],
        "discard_reason"
    ] = "missing_or_invalid_esi"

    discarded_df.loc[
        outside_range.loc[discarded_df.index],
        "discard_reason"
    ] = "esi_outside_1_to_5"

    discarded_df[TARGET_COL] = original_esi.loc[
        discarded_df.index
    ]

    return (
        valid_df.reset_index(drop=True),
        discarded_df.reset_index(drop=True),
    )


def print_distribution(name: str, df: pd.DataFrame) -> None:
    """Tampilkan distribusi absolut dan persentase ESI."""
    counts = (
        df[TARGET_COL]
        .value_counts()
        .reindex(ESI_CLASSES, fill_value=0)
    )

    percentages = (
        counts / len(df) * 100
    ).round(2)

    summary = pd.DataFrame({
        "Count": counts,
        "Percentage": percentages
    })

    print(f"\n[{name}]")
    print(summary.to_string())


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Membagi dataset ESI secara stratified menjadi "
            "80% training dan 20% testing."
        )
    )

    parser.add_argument(
        "--data-path",
        type=str,
        default="5v_cleandf.rdata",
        help="Path dataset utama RData (.rdata/.rda)."
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="dataset",
        help="Folder output untuk train.csv dan test.csv."
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Random seed untuk reproducibility."
    )

    args = parser.parse_args()

    print("=" * 64)
    print("00 — SPLIT DATASET")
    print("=" * 64)
    print(f"[CONFIG] Dataset      : {args.data_path}")
    print(f"[CONFIG] Train        : {TRAIN_SIZE:.0%}")
    print(f"[CONFIG] Test         : {TEST_SIZE:.0%}")
    print(f"[CONFIG] Stratified   : True")
    print(f"[CONFIG] Random state : {args.random_state}")
    print(f"[CONFIG] Target       : {TARGET_COL}")
    print(f"[CONFIG] ESI classes  : {ESI_CLASSES}")
    print()

    # ------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------
    df = load_dataframe(args.data_path)

    print(f"[INFO] Original rows : {len(df):,}")
    print(f"[INFO] Original cols : {len(df.columns):,}")

    # ------------------------------------------------------------
    # 2. Validate target
    # ------------------------------------------------------------
    df, discarded_df = validate_target(df)

    print(f"[INFO] Valid rows    : {len(df):,}")
    print(f"[INFO] Discarded     : {len(discarded_df):,}")

    print_distribution("FULL DATASET", df)

    # ------------------------------------------------------------
    # 3. Stratified 80:20 split
    # ------------------------------------------------------------
    train_df, test_df = train_test_split(
        df,
        train_size=TRAIN_SIZE,
        test_size=TEST_SIZE,
        random_state=args.random_state,
        stratify=df[TARGET_COL],
        shuffle=True
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # ------------------------------------------------------------
    # 4. Validate split
    # ------------------------------------------------------------
    if len(train_df) + len(test_df) != len(df):
        raise RuntimeError(
            "Jumlah baris train + test tidak sama dengan dataset valid."
        )

    # ------------------------------------------------------------
    # 5. Save output
    # ------------------------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    discarded_path = output_dir / "discarded.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    discarded_df.to_csv(discarded_path, index=False)

    # ------------------------------------------------------------
    # 6. Report
    # ------------------------------------------------------------
    print("\n" + "=" * 64)
    print("HASIL SPLIT")
    print("=" * 64)

    print(f"Train : {len(train_df):,} rows ({len(train_df) / len(df):.2%})")
    print(f"Test  : {len(test_df):,} rows ({len(test_df) / len(df):.2%})")
    print(f"Total : {len(df):,} rows")

    print_distribution("TRAINING SET", train_df)
    print_distribution("TESTING SET", test_df)

    print("\n" + "=" * 64)
    print("OUTPUT")
    print("=" * 64)
    print(f"[OK] {train_path}")
    print(f"[OK] {test_path}")
    print(f"[OK] {discarded_path}")

    print("\n[INFO] Split selesai.")
    print("[INFO] Tidak ada SMOTE atau oversampling.")
    print("[INFO] Feature selection/preprocessing belum dilakukan.")
    print("[INFO] Test set disimpan terpisah untuk evaluasi final.")


if __name__ == "__main__":
    main()
