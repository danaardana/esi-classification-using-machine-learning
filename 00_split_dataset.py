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

    # Ubah path input menjadi objek Path agar pengecekan dan operasi file lebih aman.
    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {path.resolve()}"
        )

    if path.suffix.lower() not in {".rdata", ".rda"}:
        raise ValueError(
            "Script ini hanya mendukung file RData (.rdata/.rda)."
        )

    # Baca file RData dan ambil object yang tersimpan di dalamnya.
    result = pyreadr.read_r(str(path))

    if not result:
        raise ValueError(
            f"Tidak ada object yang dapat dibaca dari: {path.resolve()}"
        )

    # Cari object berbentuk DataFrame yang akan digunakan sebagai dataset utama.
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

    # Gunakan salinan agar DataFrame input tidak diubah secara langsung.
    work = df.copy()

    # Simpan nilai ESI asli karena nilai ini tetap dibutuhkan pada data yang dibuang.
    original_esi = work[TARGET_COL].copy()

    # Konversi target ESI ke numerik; nilai yang tidak dapat dikonversi menjadi NaN.
    numeric_esi = pd.to_numeric(
        work[TARGET_COL],
        errors="coerce",
    )

    # Tandai target yang kosong atau gagal dikonversi sebagai tidak valid.
    missing_or_invalid = numeric_esi.isna()

    # Tandai target numerik yang berada di luar kelas ESI 1–5.
    outside_range = (
        numeric_esi.notna()
        & ~numeric_esi.isin(ESI_CLASSES)
    )

    # Gabungkan seluruh kondisi target tidak valid menjadi satu mask untuk filtering.
    discarded_mask = (
        missing_or_invalid
        | outside_range
    )

    # Pisahkan data yang memiliki target ESI valid untuk proses berikutnya.
    valid_df = work.loc[
        ~discarded_mask
    ].copy()

    # Simpan data dengan target tidak valid secara terpisah agar dapat diaudit.
    discarded_df = work.loc[
        discarded_mask
    ].copy()

    # Standardisasi label ESI valid menjadi integer 1–5.
    valid_df[TARGET_COL] = numeric_esi.loc[
        valid_df.index
    ].astype(int)

    # Data yang tidak digunakan disimpan untuk audit.
    # Catat alasan setiap baris dibuang agar proses filtering dapat ditelusuri.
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
    # Hitung jumlah tiap kelas ESI dan pertahankan urutan kelas 1–5.
    counts = (
        df[TARGET_COL]
        .value_counts()
        .reindex(ESI_CLASSES, fill_value=0)
    )

    # Ubah jumlah setiap kelas menjadi persentase dari keseluruhan data.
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
    # Muat dataset utama sebelum dilakukan validasi target dan pembagian data.
    df = load_dataframe(args.data_path)

    print(f"[INFO] Original rows : {len(df):,}")
    print(f"[INFO] Original cols : {len(df.columns):,}")

    # ------------------------------------------------------------
    # 2. Validate target
    # ------------------------------------------------------------
    # Hanya data dengan target ESI valid yang diteruskan ke proses split.
    df, discarded_df = validate_target(df)

    print(f"[INFO] Valid rows    : {len(df):,}")
    print(f"[INFO] Discarded     : {len(discarded_df):,}")

    print_distribution("FULL DATASET", df)

    # ------------------------------------------------------------
    # 3. Stratified 80:20 split
    # ------------------------------------------------------------
    # Bagi DataFrame secara stratified agar proporsi kelas ESI 1–5
    # pada training dan testing tetap mendekati distribusi dataset valid.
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
    # Pastikan folder output tersedia sebelum menyimpan hasil split.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    discarded_path = output_dir / "discarded.csv"

    # Simpan training, testing, dan data yang dibuang sebagai file terpisah.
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
