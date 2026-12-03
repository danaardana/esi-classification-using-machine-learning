#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analisis eksplorasi dataset ESI untuk dashboard.

Script ini KHUSUS untuk analisis dataset dan tidak melakukan split data.
Proses split tetap dilakukan oleh 00_split_dataset.py.

Input default:
    5v_cleandf.rdata
    dataset/train.csv
    dataset/test.csv
    dataset/discarded.csv (opsional)

Output:
    analysis_results/dashboard_data.json

Analisis meliputi ringkasan dataset, distribusi ESI 1-5, ketidakseimbangan
kelas, statistik umur/gender jika tersedia, missing values, duplikasi,
fitur konstan, serta distribusi ESI pada train dan test. Tidak ada analisis
Chief Complaint di sini karena tersedia pada menu tersendiri.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyreadr

# Nama kolom target yang akan dianalisis dan daftar kelas ESI yang valid.
# Script hanya menganggap nilai 1, 2, 3, 4, dan 5 sebagai label ESI valid.
TARGET_COL = "esi"
ESI_CLASSES = [1, 2, 3, 4, 5]


def json_safe(value: Any) -> Any:
    """Mengubah nilai pandas/NumPy menjadi nilai Python yang aman untuk JSON.

    Fungsi ini disediakan untuk membantu menangani tipe data khusus apabila
    suatu nilai perlu ditulis ke JSON. Nilai kosong diubah menjadi None.
    """
    if value is None:
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if pd.isna(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def load_rdata(path: Path) -> pd.DataFrame:
    """Memuat dataset original dari file RData/RDA dan mengambil DataFrame.

    Fungsi ini hanya membaca data; tidak mengubah isi dataset atau melakukan
    pembagian training/testing.
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset original tidak ditemukan: {path.resolve()}")
    result = pyreadr.read_r(str(path))
    if not result:
        raise ValueError(f"Tidak ada objek yang dapat dibaca dari: {path}")
    for object_name, obj in result.items():
        if isinstance(obj, pd.DataFrame):
            print(f"[INFO] R object digunakan: {object_name}")
            return obj
    raise TypeError(f"Tidak ditemukan DataFrame pada file: {path}")


def load_csv(path: Path, required: bool = True) -> pd.DataFrame | None:
    """Memuat CSV hasil split, seperti train.csv, test.csv, atau discarded.csv.

    Jika required=False dan file tidak ditemukan, fungsi mengembalikan None.
    Ini memungkinkan analisis dataset original tetap berjalan tanpa file split.
    """
    if not path.exists():
        if required:
            raise FileNotFoundError(f"File tidak ditemukan: {path.resolve()}")
        return None
    return pd.read_csv(path)


def normalized_esi(df: pd.DataFrame) -> pd.Series:
    """Mengonversi kolom ESI menjadi numerik.

    Nilai yang tidak bisa dikonversi, misalnya teks atau label kosong, menjadi
    NaN agar dapat dikenali sebagai target yang tidak valid.
    """
    if TARGET_COL not in df.columns:
        raise ValueError(f"Kolom target '{TARGET_COL}' tidak ditemukan dalam dataset.")
    return pd.to_numeric(df[TARGET_COL], errors="coerce")


def valid_esi_df(df: pd.DataFrame) -> pd.DataFrame:
    """Mengambil baris yang target ESI-nya valid, yaitu kelas 1 sampai 5."""
    esi = normalized_esi(df)
    valid = df.loc[esi.isin(ESI_CLASSES)].copy()
    valid[TARGET_COL] = esi.loc[valid.index].astype(int)
    return valid


def esi_distribution(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Menghitung jumlah dan persentase data untuk masing-masing ESI 1–5.

    Semua kelas selalu disertakan dalam hasil, termasuk kelas dengan jumlah 0,
    sehingga frontend dapat menggambar grafik dengan urutan kelas yang konsisten.
    """
    if TARGET_COL not in df.columns:
        return {str(c): {"count": 0, "percentage": 0.0} for c in ESI_CLASSES}
    esi = pd.to_numeric(df[TARGET_COL], errors="coerce")
    esi = esi[esi.isin(ESI_CLASSES)]
    total = len(esi)
    return {
        str(c): {
            "count": int((esi == c).sum()),
            "percentage": round(float((esi == c).sum() / total * 100), 4) if total else 0.0,
        }
        for c in ESI_CLASSES
    }


def choose_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Memilih kolom pertama yang tersedia dari beberapa nama alternatif.

    Contohnya, umur bisa bernama 'age' atau 'in_years'; gender bisa bernama
    'gender' atau 'sex'. Pencarian tidak membedakan huruf besar/kecil.
    """
    lower_to_original = {str(c).lower(): str(c) for c in df.columns}
    return next((lower_to_original[c] for c in candidates if c in lower_to_original), None)



def age_band_distribution(df: pd.DataFrame, age_col: str | None) -> list[dict[str, Any]]:
    """Distribusi kelompok umur; persentase dihitung dari umur valid."""
    if not age_col or age_col not in df.columns:
        return []
    ages = pd.to_numeric(df[age_col], errors="coerce")
    ages = ages[ages.notna()]
    if ages.empty:
        return []
    # Kelompok usia 10-tahunan dengan interval setengah terbuka [batas bawah, batas atas).
    # Contoh: [18, 28) berarti usia bulat 18–27; [108, 118) berarti 108–117.
    # Rentang mencakup usia maksimum yang diketahui (108) tanpa tumpang tindih.
    bins = [18, 28, 38, 48, 58, 68, 78, 88, 98, 108, 118]
    labels = ["18–27", "28–37", "38–47", "48–57", "58–67",
              "68–77", "78–87", "88–97", "98–107", "108–117"]
    grouped = pd.cut(ages, bins=bins, labels=labels, right=False, include_lowest=True)
    counts = grouped.value_counts(sort=False).reindex(labels, fill_value=0)
    total = int(counts.sum())
    return [
        {"range": label, "count": int(count),
         "percentage": round(float(count / total * 100), 4) if total else 0.0}
        for label, count in counts.items()
    ]


def demographic_summary(df: pd.DataFrame, age_col: str | None,
                        gender_col: str | None) -> dict[str, Any]:
    """Ringkasan umur dan gender untuk satu subset dataset."""
    n = len(df)
    age = None
    if age_col and age_col in df.columns:
        raw_age = df[age_col]
        ages = pd.to_numeric(raw_age, errors="coerce")
        valid_ages = ages.dropna()
        age = {
            "column": age_col,
            "count": int(valid_ages.size),
            "missing_or_non_numeric": int(ages.isna().sum()),
            "mean": round(float(valid_ages.mean()), 2) if not valid_ages.empty else None,
            "median": round(float(valid_ages.median()), 2) if not valid_ages.empty else None,
            "std": round(float(valid_ages.std()), 2) if len(valid_ages) > 1 else (0.0 if len(valid_ages) == 1 else None),
            "min": round(float(valid_ages.min()), 2) if not valid_ages.empty else None,
            "max": round(float(valid_ages.max()), 2) if not valid_ages.empty else None,
            "q1": round(float(valid_ages.quantile(.25)), 2) if not valid_ages.empty else None,
            "q3": round(float(valid_ages.quantile(.75)), 2) if not valid_ages.empty else None,
            "age_band_distribution": age_band_distribution(df, age_col),
        }
    gender = []
    if gender_col and gender_col in df.columns:
        values = df[gender_col].astype("string").str.strip()
        values = values.mask(values.eq(""), pd.NA).fillna("Missing")
        counts = values.value_counts(dropna=False)
        denom = int(counts.sum())
        gender = [
            {"label": str(label), "count": int(count),
             "percentage": round(float(count / denom * 100), 4) if denom else 0.0}
            for label, count in counts.items()
        ]
    return {"rows": int(n), "age": age, "gender_column": gender_col,
            "gender_distribution": gender}


def demographics_by_esi(df: pd.DataFrame, age_col: str | None,
                       gender_col: str | None) -> dict[str, Any]:
    """Ringkasan demografi per kelas ESI; persentase gender per kelas."""
    result: dict[str, Any] = {}
    if TARGET_COL not in df.columns:
        return {str(c): {"rows": 0, "age": None, "gender_distribution": []}
                for c in ESI_CLASSES}
    esi = pd.to_numeric(df[TARGET_COL], errors="coerce")
    for cls in ESI_CLASSES:
        subset = df.loc[esi.eq(cls)]
        summary = demographic_summary(subset, age_col, gender_col)
        result[str(cls)] = {
            "rows": summary["rows"],
            "age": summary["age"],
            "gender_column": summary["gender_column"],
            "gender_distribution": summary["gender_distribution"],
        }
    return result

def build_summary(original: pd.DataFrame, train: pd.DataFrame | None,
                  test: pd.DataFrame | None, discarded: pd.DataFrame | None,
                  source_files: dict[str, str | None]) -> dict:
    """Menyusun seluruh hasil EDA dalam satu struktur dictionary untuk JSON.

    Analisis yang dirangkum meliputi:
    - ukuran dataset dan jumlah fitur;
    - distribusi target ESI dan kelas dominan/minoritas;
    - missing values dan duplikasi;
    - statistik umur serta distribusi gender jika kolom tersedia;
    - tipe fitur dan fitur konstan;
    - distribusi ESI pada data training/testing jika file tersedia.

    Chief Complaint tidak dianalisis di sini karena sudah memiliki menu khusus.
    """
    # Ringkasan jumlah baris sebelum dan sesudah memvalidasi target ESI.
    original_total = len(original)
    valid = valid_esi_df(original)
    valid_total = len(valid)
    discarded_total = len(discarded) if discarded is not None else original_total - valid_total
    age_col = choose_column(original, ["age", "in_years"])
    gender_col = choose_column(original, ["gender", "sex"])

    # Demografi diringkas untuk dataset original, data valid ESI, training,
    # testing, dan masing-masing kelas ESI. Train/test menggunakan kolom yang
    # ditemukan pada dataset original agar hasilnya konsisten.
    demographic_sets: dict[str, Any] = {
        "original_all_rows": demographic_summary(original, age_col, gender_col),
        "original_valid_esi": demographic_summary(valid, age_col, gender_col),
        "training": demographic_summary(train, age_col, gender_col) if train is not None else None,
        "testing": demographic_summary(test, age_col, gender_col) if test is not None else None,
        "by_esi": {
            "original_valid_esi": demographics_by_esi(valid, age_col, gender_col),
            "training": demographics_by_esi(train, age_col, gender_col) if train is not None else None,
            "testing": demographics_by_esi(test, age_col, gender_col) if test is not None else None,
        },
    }

    # Hitung missing value per kolom. Hanya 20 kolom dengan missing terbanyak
    # disertakan dalam daftar detail JSON agar ukuran output tetap terkendali.
    missing_counts = original.isna().sum()
    missing_by_feature = [
        {"feature": str(col), "count": int(count),
         "percentage": round(float(count / original_total * 100), 4) if original_total else 0.0}
        for col, count in missing_counts.items() if int(count) > 0
    ]
    missing_by_feature.sort(key=lambda x: (-x["count"], x["feature"]))

    # Ringkasan tipe data digunakan untuk menunjukkan komposisi fitur serta
    # mendeteksi fitur konstan yang tidak memiliki variasi nilai.
    feature_types = original.dtypes.astype(str)
    feature_overview = {
        "numeric": int(sum(pd.api.types.is_numeric_dtype(original[c]) for c in original.columns)),
        "categorical_or_other": int(sum(not pd.api.types.is_numeric_dtype(original[c]) for c in original.columns)),
        "constant": int(sum(original[c].nunique(dropna=False) <= 1 for c in original.columns)),
    }
    constant_features = [str(c) for c in original.columns if original[c].nunique(dropna=False) <= 1]

    # Statistik umur dihitung hanya jika kolom umur ditemukan dan memiliki
    # setidaknya satu nilai numerik yang tidak kosong.
    age_stats = None
    age_histogram = []
    if age_col:
        ages = pd.to_numeric(original[age_col], errors="coerce").dropna()
        if not ages.empty:
            age_stats = {
                "column": age_col, "count": int(ages.size),
                "missing": int(original[age_col].isna().sum()),
                "mean": round(float(ages.mean()), 2),
                "median": round(float(ages.median()), 2),
                "std": round(float(ages.std()), 2) if len(ages) > 1 else 0.0,
                "min": round(float(ages.min()), 2), "max": round(float(ages.max()), 2),
                "q1": round(float(ages.quantile(.25)), 2),
                "q3": round(float(ages.quantile(.75)), 2),
            }
            # Gunakan interval yang sama dengan age_band_distribution agar
            # seluruh visualisasi demografi konsisten dan tidak ambigu.
            age_bins = [18, 28, 38, 48, 58, 68, 78, 88, 98, 108, 118]
            age_labels = ["18–27", "28–37", "38–47", "48–57", "58–67",
                          "68–77", "78–87", "88–97", "98–107", "108–117"]
            grouped_ages = pd.cut(ages, bins=age_bins, labels=age_labels,
                                  right=False, include_lowest=True)
            age_counts = grouped_ages.value_counts(sort=False).reindex(age_labels, fill_value=0)
            age_histogram = [
                {"range": label, "count": int(count)}
                for label, count in age_counts.items()
            ]

    # Ubah gender menjadi string SEBELUM mengisi nilai kosong. Urutan ini penting
    # karena kolom bertipe pandas Categorical dapat menolak kategori baru
    # seperti "Missing" jika fillna() dipanggil sebelum konversi tipe.
    gender_distribution = []
    if gender_col:
        vals = original[gender_col].astype("string").fillna("Missing").value_counts(dropna=False)
        gender_distribution = [
            {"label": str(label), "count": int(count),
             "percentage": round(float(count / original_total * 100), 4) if original_total else 0.0}
            for label, count in vals.items()
        ]

    # Distribusi dataset valid dibandingkan dengan distribusi hasil split.
    # Data training/testing bersifat opsional; jika tidak tersedia, hasilnya
    # tetap memiliki struktur kelas ESI 1–5 dengan jumlah nol.
    original_dist = esi_distribution(valid)
    train_dist = esi_distribution(train) if train is not None else esi_distribution(pd.DataFrame(columns=[TARGET_COL]))
    test_dist = esi_distribution(test) if test is not None else esi_distribution(pd.DataFrame(columns=[TARGET_COL]))
    # Kelas dominan adalah kelas dengan jumlah tertinggi; kelas minoritas adalah
    # kelas dengan jumlah terendah. Rasio imbalance = jumlah mayoritas/minoritas.
    counts = {int(k): v["count"] for k, v in original_dist.items()}
    present_counts = [v for v in counts.values() if v > 0]
    majority_class = max(ESI_CLASSES, key=lambda c: counts[c]) if valid_total else None
    minority_class = min(ESI_CLASSES, key=lambda c: counts[c]) if valid_total else None
    imbalance_ratio = (max(present_counts) / min(present_counts)) if present_counts and min(present_counts) > 0 else None

    # Struktur dictionary di bawah menjadi kontrak data untuk index.html.
    # Jika nama field diubah, bagian pembacaan JSON di frontend juga perlu
    # disesuaikan agar grafik dan kartu statistik tetap dapat ditampilkan.
    return {
        "generated_by": "00_dataset_demographics.py",
        "dataset": {
            "original_total": int(original_total),
            "valid_esi_total": int(valid_total),
            "discarded_total": int(discarded_total),
            "training_total": int(len(train)) if train is not None else None,
            "testing_total": int(len(test)) if test is not None else None,
            "feature_total": int(original.shape[1]),
            "train_test_total": int(len(train) + len(test)) if train is not None and test is not None else None,
            "train_ratio": round(len(train) / valid_total * 100, 4) if train is not None and valid_total else None,
            "test_ratio": round(len(test) / valid_total * 100, 4) if test is not None and valid_total else None,
            "duplicate_rows": int(original.duplicated().sum()),
        },
        "missing": {
            "esi": int(normalized_esi(original).isna().sum()),
            "age": int(original[age_col].isna().sum()) if age_col else None,
            "total_cells": int(original.isna().sum().sum()),
            "total_cells_percentage": round(float(original.isna().sum().sum() / (original.shape[0] * original.shape[1]) * 100), 4) if original.size else 0.0,
            "features_with_missing": int((missing_counts > 0).sum()),
            "by_feature": missing_by_feature[:20],
        },
        "esi_distribution": {
            "original_valid": original_dist,
            "training": train_dist,
            "testing": test_dist,
        },
        "class_balance": {
            "majority_class": majority_class,
            "majority_count": int(counts[majority_class]) if majority_class is not None else 0,
            "minority_class": minority_class,
            "minority_count": int(counts[minority_class]) if minority_class is not None else 0,
            "majority_minority_ratio": round(float(imbalance_ratio), 4) if imbalance_ratio is not None else None,
        },
        "demographics": {"age": age_stats, "age_histogram": age_histogram,
                         "gender_column": gender_col, "gender_distribution": gender_distribution,
                         "comparisons": demographic_sets},
        "quality": {**feature_overview, "constant_features": constant_features[:30],
                    "duplicate_rows": int(original.duplicated().sum())},
        "features": {
            "gender_or_sex": gender_col,
            "age": age_col,
            "chief_complaint_prefix": "cc_*",
            "chief_complaint_count": int(sum(str(c).startswith("cc_") for c in original.columns)),
            "numeric_count": feature_overview["numeric"],
            "categorical_or_other_count": feature_overview["categorical_or_other"],
            "types": [{"feature": str(c), "dtype": str(feature_types[c])} for c in original.columns],
        },
        "target": {"name": TARGET_COL, "classes": ESI_CLASSES, "type": "multiclass classification"},
        "split": {"train_percentage": 80, "test_percentage": 20, "strategy": "stratified", "random_state": 42},
        "source_files": source_files,
    }


def main() -> None:
    """Titik awal program: membaca input, menjalankan EDA, lalu menulis JSON."""
    # Argumen dapat diubah saat menjalankan script tanpa mengedit kode sumber.
    parser = argparse.ArgumentParser(description="EDA dataset ESI; tidak melakukan split data.")
    parser.add_argument("--data-path", default="5v_cleandf.rdata", help="Path dataset original RData/RDA.")
    parser.add_argument("--train-path", default="dataset/train.csv", help="Path train.csv hasil script split.")
    parser.add_argument("--test-path", default="dataset/test.csv", help="Path test.csv hasil script split.")
    parser.add_argument("--discarded-path", default="dataset/discarded.csv", help="Path discarded.csv (opsional).")
    parser.add_argument("--output-dir", default="analysis_results", help="Folder output JSON analisis.")
    args = parser.parse_args()

    data_path, train_path, test_path, discarded_path = map(Path, [args.data_path, args.train_path, args.test_path, args.discarded_path])
    output_dir = Path(args.output_dir)
    print("=" * 60)
    print("ESI DATASET EDA — ANALISIS SAJA, TANPA SPLIT")
    print("=" * 60)
    # 1. Baca dataset original dan, jika tersedia, file hasil split.
    #    Script ini tidak membuat train/test; tugas tersebut tetap milik
    #    00_split_dataset.py.
    original = load_rdata(data_path)
    train = load_csv(train_path, required=False)
    test = load_csv(test_path, required=False)
    discarded = load_csv(discarded_path, required=False)
    # 2. Hitung seluruh ringkasan EDA dan catat sumber file yang digunakan.
    summary = build_summary(original, train, test, discarded, {
        "original": str(data_path), "training": str(train_path) if train is not None else None,
        "testing": str(test_path) if test is not None else None,
        "discarded": str(discarded_path) if discarded is not None else None,
    })
    # 3. Buat folder output jika belum ada, lalu simpan hasil sebagai JSON.
    #    JSON ini dibaca oleh index.html untuk mengisi kartu dan grafik dashboard.
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "dashboard_data.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)

    # 4. Tampilkan ringkasan singkat ke terminal agar pengguna dapat memeriksa
    #    hasil utama tanpa harus membuka file JSON.
    d = summary["dataset"]
    cb = summary["class_balance"]
    print(f"Total data original : {d['original_total']:,}")
    print(f"Data valid ESI 1–5  : {d['valid_esi_total']:,}")
    print(f"Data discarded      : {d['discarded_total']:,}")
    print(f"Total fitur         : {d['feature_total']:,}")
    print(f"Duplikasi baris     : {d['duplicate_rows']:,}")
    print(f"Kelas dominan       : ESI {cb['majority_class']}")
    print(f"Kelas minoritas     : ESI {cb['minority_class']}")
    print(f"Output              : {output_path.resolve()}")


if __name__ == "__main__":
    main()
