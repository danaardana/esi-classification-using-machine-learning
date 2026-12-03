#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analisis distribusi seluruh fitur Chief Complaint (CC) terhadap ESI.

Seluruh fitur CC eksplisit dianalisis sebagai satu kumpulan (All CC), tanpa
membagi hasil berdasarkan skenario All CC, Top-K CC, atau Common CC.

Seleksi fitur tidak dilakukan dalam script ini. Distribusi dihitung pada
gabungan train dan test yang memiliki target ESI valid (1-5), sehingga hasil
digunakan untuk analisis deskriptif, bukan untuk melatih atau mengevaluasi model.
"""

import importlib.util
import json
from pathlib import Path

import pandas as pd


# ============================================================================
# KONFIGURASI
# Ubah nilai pada bagian ini jika lokasi dataset, model, atau output berbeda.
# ============================================================================

TRAIN_PATH = Path("dataset/train.csv")
TEST_PATH = Path("dataset/test.csv")
MODEL_DIR = Path("model")

# Folder khusus untuk seluruh hasil analisis distribusi CC.
OUTPUT_DIR = Path("analysis_results/representation_distribution")

# Script 04 digunakan untuk memanfaatkan fungsi pemuatan data, metadata,
# validasi kolom, dan identifikasi fitur CC yang sudah dipakai pada eksperimen.
COMMON_SCRIPT = Path(__file__).with_name("04_common.py")

# Urutan level ESI yang dianalisis.
ESI_LABELS = [1, 2, 3, 4, 5]


def load_module(path, module_name):
    """Memuat modul Python lain berdasarkan lokasi file-nya."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Script tidak ditemukan: {path}")

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Tidak dapat memuat modul dari: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def distribution_table(data, target_col, cc_features):
    """
    Menghitung distribusi setiap CC pada masing-masing level ESI.

    percentage_within_esi:
        Proporsi record dengan CC tertentu terhadap seluruh record pada ESI
        tersebut. Nilai antar-CC tidak harus berjumlah 100% karena satu record
        dapat memiliki lebih dari satu CC aktif.

    percentage_within_cc:
        Proporsi record CC tertentu yang berada pada masing-masing ESI.
        Untuk setiap CC yang muncul, persentase ESI 1-5 berjumlah 100%.
    """
    esi_totals = {
        esi: int((data[target_col] == esi).sum())
        for esi in ESI_LABELS
    }

    rows = []
    for feature in cc_features:
        # Nilai CC > 0 dianggap aktif; nilai kosong/non-numerik dianggap 0.
        active = pd.to_numeric(data[feature], errors="coerce").fillna(0) > 0

        counts = {
            esi: int(((data[target_col] == esi) & active).sum())
            for esi in ESI_LABELS
        }
        total_cc = sum(counts.values())

        for esi in ESI_LABELS:
            count = counts[esi]
            rows.append({
                "chief_complaint": feature,
                "esi": esi,
                "count": count,
                "esi_total_records": esi_totals[esi],
                "cc_total_records": total_cc,
                "percentage_within_esi": (
                    count / esi_totals[esi] * 100
                    if esi_totals[esi] else 0.0
                ),
                "percentage_within_cc": (
                    count / total_cc * 100
                    if total_cc else 0.0
                ),
            })

    return pd.DataFrame(rows), esi_totals


def wide(long_df, value_column):
    """Mengubah tabel long menjadi satu baris per CC dan satu kolom per ESI."""
    result = long_df.pivot(
        index="chief_complaint",
        columns="esi",
        values=value_column,
    ).fillna(0)

    result.columns = [f"ESI_{int(column)}" for column in result.columns]
    expected_columns = [f"ESI_{esi}" for esi in ESI_LABELS]

    return result.reindex(
        columns=expected_columns,
        fill_value=0,
    ).reset_index()


def main():
    # Gunakan fungsi dari 04_common.py agar aturan pemuatan dan identifikasi
    # fitur CC konsisten dengan pipeline eksperimen utama.
    common = load_module(COMMON_SCRIPT, "common_cc_module")

    train = common.load_dataframe(TRAIN_PATH)
    test = common.load_dataframe(TEST_PATH)

    # Nama kolom target ESI dibaca dari metadata model yang sudah dilatih.
    # Metadata dipakai hanya untuk mengenali kolom target, bukan untuk
    # mengambil prediksi atau melakukan evaluasi model.
    baseline_dir = MODEL_DIR / common.CLASS_WEIGHT_SCENARIO / common.MODEL_NAMES[0]
    _, metadata = common.load_model_and_metadata(baseline_dir)
    target_col, _, _ = common.get_target_and_base_features(metadata)

    # Validasi struktur dataset sebelum penggabungan.
    common.validate_basic_columns(train, test, target_col)
    train = common.prepare_target(train, target_col)
    test = common.prepare_target(test, target_col)

    # Ambil seluruh fitur CC eksplisit dengan prefix cc_. Fitur cc_other
    # dikecualikan mengikuti definisi fitur pada script 03 dan 04.
    all_cc = common.get_explicit_cc_features(train.columns)
    if not all_cc:
        raise ValueError("Tidak ditemukan fitur CC eksplisit dengan prefix cc_.")

    # Pastikan seluruh fitur CC tersedia pada kedua bagian dataset agar
    # penggabungan tidak menghasilkan kolom yang tidak sebanding.
    missing_test = [feature for feature in all_cc if feature not in test.columns]
    if missing_test:
        raise ValueError(f"Fitur CC tidak tersedia di test: {missing_test}")

    selected_columns = [target_col] + all_cc

    # Train dan test digabung hanya untuk memperoleh gambaran distribusi
    # deskriptif pada seluruh data dengan ESI valid (1-5).
    data = pd.concat(
        [train[selected_columns], test[selected_columns]],
        ignore_index=True,
    )
    data = common.prepare_target(data, target_col)

    # Hitung frekuensi CC pada training set sebagai informasi pendamping.
    # Frekuensi ini tidak digunakan untuk menyeleksi atau membatasi CC.
    training_frequency = common.calculate_cc_frequency(train, all_cc)

    # Urutkan seluruh CC berdasarkan frekuensi training dari terbesar ke
    # terkecil; nama fitur menjadi pemecah seri agar urutan selalu konsisten.
    ranked_cc = sorted(
        all_cc,
        key=lambda feature: (-int(training_frequency.get(feature, 0)), feature),
    )

    long_df, esi_totals = distribution_table(data, target_col, ranked_cc)

    # Bentuk tabel ringkas: jumlah record, prevalensi dalam tiap ESI,
    # dan komposisi ESI untuk setiap CC.
    counts = wide(long_df, "count").rename(columns={
        f"ESI_{esi}": f"count_ESI_{esi}" for esi in ESI_LABELS
    })
    within_esi = wide(long_df, "percentage_within_esi").rename(columns={
        f"ESI_{esi}": f"prevalence_ESI_{esi}_pct" for esi in ESI_LABELS
    })
    within_cc = wide(long_df, "percentage_within_cc").rename(columns={
        f"ESI_{esi}": f"distribution_ESI_{esi}_pct" for esi in ESI_LABELS
    })

    summary = counts.merge(
        within_esi, on="chief_complaint"
    ).merge(
        within_cc, on="chief_complaint"
    )

    # Tambahkan frekuensi dan persentase kemunculan pada training set.
    # Penyebutnya adalah jumlah record training dengan ESI valid.
    summary["training_frequency"] = summary["chief_complaint"].map(
        training_frequency
    )
    summary["training_occurrence_percentage"] = (
        summary["training_frequency"] / len(train) * 100
        if len(train) else 0.0
    )

    # Rank hanya menunjukkan urutan frekuensi CC pada training set.
    summary["rank"] = summary["chief_complaint"].map(
        {feature: rank for rank, feature in enumerate(ranked_cc, start=1)}
    )
    summary["total_cc_records"] = summary[
        [f"count_ESI_{esi}" for esi in ESI_LABELS]
    ].sum(axis=1)

    summary.sort_values("rank", inplace=True)
    summary.reset_index(drop=True, inplace=True)

    # Simpan hasil ke folder yang dikonfigurasi di bagian awal script.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "all_cc_distribution.csv"
    json_path = OUTPUT_DIR / "all_cc_distribution.json"
    summary_path = OUTPUT_DIR / "representation_distribution_summary.json"

    summary.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # JSON long format mempertahankan satu baris untuk setiap pasangan CC-ESI,
    # sedangkan summary_table berisi format lebar yang lebih mudah dibaca.
    payload = {
        "analysis": "All explicit CC features; no Top-K/Common CC scenario filtering.",
        "target": target_col,
        "cc_count": len(all_cc),
        "dataset_scope": (
            "Gabungan train dan test dengan target ESI valid 1-5; "
            "digunakan untuk analisis deskriptif."
        ),
        "train_rows_valid_esi": int(len(train)),
        "test_rows_valid_esi": int(len(test)),
        "combined_rows_valid_esi": int(len(data)),
        "esi_totals": {str(esi): count for esi, count in esi_totals.items()},
        "training_frequency_order": ranked_cc,
        "definitions": {
            "prevalence_ESI": (
                "Jumlah record dengan CC pada ESI tertentu / seluruh record "
                "pada ESI tersebut * 100."
            ),
            "distribution_ESI": (
                "Jumlah record dengan CC pada ESI tertentu / seluruh record "
                "dengan CC tersebut * 100."
            ),
            "training_occurrence_percentage": (
                "Frekuensi CC pada training set / jumlah record training "
                "dengan ESI valid * 100."
            ),
        },
        "distribution_long": long_df.to_dict(orient="records"),
        "summary_table": summary.to_dict(orient="records"),
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    # File ringkasan terpisah memuat lokasi output dan cakupan analisis.
    overview = {
        "analysis": "Distribusi seluruh CC tanpa pembagian skenario.",
        "target": target_col,
        "cc_count": len(all_cc),
        "train_rows_valid_esi": int(len(train)),
        "test_rows_valid_esi": int(len(test)),
        "combined_rows_valid_esi": int(len(data)),
        "esi_totals": {str(esi): count for esi, count in esi_totals.items()},
        "outputs": {
            "csv": str(csv_path),
            "json": str(json_path),
        },
    }

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(overview, file, indent=2, ensure_ascii=False)

    print(f"Jumlah seluruh CC dianalisis: {len(all_cc)}")
    print(f"Jumlah record train valid ESI: {len(train)}")
    print(f"Jumlah record test valid ESI: {len(test)}")
    print(f"Jumlah record gabungan valid ESI: {len(data)}")
    print(f"CSV distribusi: {csv_path}")
    print(f"JSON distribusi: {json_path}")
    print(f"Ringkasan analisis: {summary_path}")
    print("Analisis bersifat deskriptif; tidak melatih atau mengevaluasi model.")


if __name__ == "__main__":
    main()
