# README --- 05 Analysis

## 1. Tujuan

Script `05_analysis.py` merupakan tahap akhir analisis eksperimen
klasifikasi 5 tingkat Emergency Severity Index (ESI).

Script ini **tidak melakukan training ulang model**. Fungsinya adalah
mengumpulkan hasil eksperimen yang sudah tersedia, kemudian
membandingkan performa tiga representasi Chief Complaint (CC):

1.  All CC
2.  Top-K CC
3.  Common CC

Masing-masing skenario dibandingkan menggunakan tiga model:

1.  Logistic Regression
2.  Random Forest
3.  XGBoost

Untuk menjaga perbandingan tetap konsisten, seluruh skenario yang
digunakan pada analisis akhir menggunakan **class weight Weight 1.2**.

------------------------------------------------------------------------

## 2. Skenario yang Dibandingkan

### All CC

All CC menggunakan seluruh fitur Chief Complaint yang termasuk dalam
feature policy baseline.

Hasil yang digunakan berasal dari eksperimen class-weight:

``` text
Weight 1.2
```

Lokasi hasil:

``` text
evaluation_results/
└── weight_1.2/
    ├── logistic_regression/
    │   └── metrics.json
    ├── random_forest/
    │   └── metrics.json
    └── xgboost/
        └── metrics.json
```

All CC tidak dilatih ulang oleh `05_analysis.py`.

------------------------------------------------------------------------

### Top-K CC

Top-K CC menggunakan hasil eksperimen dari:

``` text
03_top_k.py
```

Fitur CC dibatasi pada K Chief Complaint dengan frekuensi tertinggi pada
data training.

Hasil disimpan pada:

``` text
analysis_results/
└── top_k/
    ├── feature_selection.json
    ├── logistic_regression/
    │   └── metrics.json
    ├── random_forest/
    │   └── metrics.json
    └── xgboost/
        └── metrics.json
```

Eksperimen Top-K menggunakan Weight 1.2.

------------------------------------------------------------------------

### Common CC

Common CC menggunakan hasil eksperimen dari:

``` text
04_common.py
```

Fitur CC dipilih berdasarkan occurrence yang memenuhi threshold
rata-rata occurrence pada data training.

Hasil disimpan pada:

``` text
analysis_results/
└── common_cc/
    ├── feature_selection.json
    ├── logistic_regression/
    │   └── metrics.json
    ├── random_forest/
    │   └── metrics.json
    └── xgboost/
        └── metrics.json
```

Eksperimen Common CC juga menggunakan Weight 1.2.

------------------------------------------------------------------------

## 3. Jumlah Eksperimen yang Dibandingkan

Terdapat:

``` text
3 skenario CC × 3 model = 9 hasil eksperimen
```

Sehingga kombinasi yang dibandingkan adalah:

  Skenario                   Logistic Regression   Random Forest   XGBoost
  -------------------------- --------------------- --------------- ---------
  All CC --- Weight 1.2      ✓                     ✓               ✓
  Top-K CC --- Weight 1.2    ✓                     ✓               ✓
  Common CC --- Weight 1.2   ✓                     ✓               ✓

Semua hasil berasal dari test set yang sama sehingga performa
antar-skenario dapat dibandingkan secara langsung.

------------------------------------------------------------------------

## 4. Metrik Perbandingan

`05_analysis.py` membandingkan beberapa metrik klasifikasi:

-   Accuracy
-   Balanced Accuracy
-   Precision Macro
-   Recall Macro
-   F1-Score Macro
-   AUROC OvR Macro

Selain metrik klasifikasi, hasil analisis juga mempertimbangkan
kesalahan triase:

-   Undertriage
-   Overtriage

Metrik tersebut digunakan untuk melihat performa model secara
keseluruhan serta pola kesalahan berdasarkan tingkat ESI.

------------------------------------------------------------------------

## 5. Undertriage dan Overtriage

Analisis kesalahan triase menggunakan hubungan antara ESI aktual dan ESI
prediksi.

### Undertriage

``` text
predicted ESI > actual ESI
```

Artinya model memberikan prediksi tingkat ESI yang lebih rendah daripada
tingkat aktual.

### Overtriage

``` text
predicted ESI < actual ESI
```

Artinya model memberikan prediksi tingkat ESI yang lebih tinggi daripada
tingkat aktual.

Kesalahan tersebut dihitung dari confusion matrix hasil evaluasi
masing-masing model.

------------------------------------------------------------------------

## 6. All CC sebagai Baseline

All CC digunakan sebagai **baseline/reference** dalam perbandingan
feature representation.

Baseline menggunakan:

``` text
All CC
Class weight = Weight 1.2
```

Kemudian hasilnya dibandingkan dengan:

``` text
Top-K CC
Common CC
```

Tujuan perbandingan adalah melihat bagaimana perubahan representasi
Chief Complaint memengaruhi performa klasifikasi ketika model dan
skenario class weight tetap dikendalikan.

------------------------------------------------------------------------

## 7. Tidak Ada Training Ulang

`05_analysis.py` hanya membaca hasil eksperimen yang telah tersedia.

Alur sederhananya:

``` text
01_training_models.py
        │
        ▼
Analisis class weight
        │
        ▼
Weight 1.2 dipilih
        │
        ├─────────────────────┐
        ▼                     ▼
02_evaluating_models.py   03_top_k.py
        │                     │
        │                     ▼
        │               Top-K CC results
        │
        ▼
All CC results

04_common.py
        │
        ▼
Common CC results
        │
        └──────────┬──────────┘
                   ▼
            05_analysis.py
                   │
                   ▼
        Perbandingan 9 kombinasi
```

Dengan demikian, `05_analysis.py` tidak mengubah model, fitur,
preprocessing, atau hasil evaluasi yang telah diperoleh pada tahap
sebelumnya.

------------------------------------------------------------------------

## 8. Input Hasil

Sumber hasil yang dibaca:

### All CC

``` text
evaluation_results/weight_1.2/<model>/metrics.json
```

### Top-K CC

``` text
analysis_results/top_k/<model>/metrics.json
```

### Common CC

``` text
analysis_results/common_cc/<model>/metrics.json
```

Feature selection juga tersedia pada:

``` text
analysis_results/top_k/feature_selection.json
analysis_results/common_cc/feature_selection.json
```

------------------------------------------------------------------------

## 9. Output

Hasil akhir analisis disimpan pada:

``` text
analysis_results/
├── all_cc/
│   └── reference.json
└── comparison.csv
```

### `all_cc/reference.json`

Menyimpan informasi hasil All CC yang digunakan sebagai
reference/baseline.

### `comparison.csv`

Berisi perbandingan hasil dari seluruh kombinasi:

``` text
All CC × 3 model
Top-K CC × 3 model
Common CC × 3 model
```

File ini dapat digunakan untuk analisis lebih lanjut atau ditampilkan
pada dashboard.

------------------------------------------------------------------------

## 10. Cara Membaca Hasil Perbandingan

Perbandingan dilakukan pada dua tingkat.

### Perbandingan antar-model

Untuk setiap representasi CC, performa:

``` text
Logistic Regression
vs
Random Forest
vs
XGBoost
```

dapat dibandingkan berdasarkan metrik evaluasi.

### Perbandingan antar-representasi CC

Untuk model yang sama, performa:

``` text
All CC
vs
Top-K CC
vs
Common CC
```

dapat dibandingkan.

Dengan demikian, hasil akhir dapat menunjukkan apakah pembatasan fitur
Chief Complaint memberikan perubahan performa dibandingkan baseline All
CC.

------------------------------------------------------------------------

## 11. Struktur Keseluruhan Eksperimen

Struktur output utama yang digunakan dalam penelitian:

``` text
model/
├── weight_1.2/
│   ├── logistic_regression/
│   ├── random_forest/
│   └── xgboost/
├── top_k/
│   ├── logistic_regression/
│   ├── random_forest/
│   └── xgboost/
└── common_cc/
    ├── logistic_regression/
    ├── random_forest/
    └── xgboost/

evaluation_results/
└── weight_1.2/
    ├── logistic_regression/
    ├── random_forest/
    └── xgboost/

analysis_results/
├── top_k/
├── common_cc/
├── all_cc/
└── comparison.csv
```

------------------------------------------------------------------------

## 12. Cara Menjalankan

Setelah seluruh eksperimen sebelumnya selesai dan file hasil tersedia,
jalankan:

``` bash
python 05_analysis.py
```

Script akan membaca hasil yang sudah tersedia dan membuat hasil
perbandingan akhir.

Tidak diperlukan proses training ulang pada tahap ini.

------------------------------------------------------------------------

## 13. Ringkasan Tahap Akhir

Secara ringkas:

``` text
Weight 1.2 dipilih
        │
        ▼
┌───────────────────────────────┐
│                               │
│ All CC     Top-K CC   Common CC
│   │           │          │
│   └───────────┼──────────┘
│               ▼
│       LR / RF / XGBoost
│               │
└───────────────┘
                │
                ▼
      9 hasil eksperimen
                │
                ▼
   Accuracy / Balanced Accuracy
   Precision / Recall / F1
   AUROC
   Undertriage / Overtriage
                │
                ▼
       comparison.csv
```

Hasil `05_analysis.py` menjadi dasar untuk analisis akhir dan penyajian
perbandingan performa tiga representasi Chief Complaint.
