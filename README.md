# ESI Classification Using Machine Learning

## 1. Deskripsi Program

Program ini merupakan implementasi eksperimen klasifikasi tingkat kegawatan pasien berdasarkan lima tingkat Emergency Severity Index (ESI) menggunakan pendekatan Machine Learning.

Penelitian menggunakan data pra-triase yang terdiri dari informasi demografis dan Chief Complaint (CC) sebagai fitur masukan untuk memprediksi tingkat ESI pasien.

Terdapat tiga algoritma klasifikasi yang digunakan:

1. Logistic Regression
2. Random Forest
3. XGBoost

Program melakukan eksperimen terhadap beberapa konfigurasi class weight dan representasi fitur Chief Complaint untuk mengetahui pengaruhnya terhadap performa klasifikasi.

## 2. Skenario Eksperimen

### 2.1 Class Weight

Menguji lima konfigurasi pembobotan kelas:

- Balanced
- Weight 1.2
- Weight 1.5
- Weight 1.7
- Weight 2.0

Pembobotan manual diterapkan pada kelas ESI 1 dan ESI 5, sedangkan kelas lainnya menggunakan bobot 1.0.

### 2.2 Representasi Chief Complaint

Terdapat tiga pendekatan representasi fitur:

- **All CC:** Menggunakan seluruh fitur Chief Complaint yang memenuhi kriteria seleksi.
- **Top-K CC:** Menggunakan 20 fitur Chief Complaint dengan frekuensi kemunculan tertinggi berdasarkan data training.
- **Common CC:** Memilih fitur Chief Complaint berdasarkan persentase kemunculan yang memenuhi atau melebihi threshold.

Ketiga pendekatan menggunakan konfigurasi class weight 1.2.

## 3. Struktur Program

| File | Fungsi |
|---|---|
| `00_split_dataset.py` | Validasi dan pembagian dataset menjadi training dan testing. |
| `00_dataset.py` | Membuat ringkasan karakteristik dataset untuk visualisasi dashboard. |
| `01_training_models.py` | Melatih tiga algoritma menggunakan lima konfigurasi class weight. |
| `02_evaluating_models.py` | Mengevaluasi seluruh model hasil pelatihan. |
| `03_top_k.py` | Menjalankan eksperimen representasi Top-K CC. |
| `04_common.py` | Menjalankan eksperimen representasi Common CC. |
| `05_analysis.py` | Menggabungkan dan membandingkan hasil ketiga representasi CC. |

## 4. Dokumentasi Setiap Program

Dokumentasi teknis masing-masing program tersedia secara terpisah di dalam folder `README/`.

| Dokumentasi | Program | Isi Dokumentasi |
|---|---|---|
| `00_split_dataset.md` | `00_split_dataset.py` | Validasi data, stratified split, dan penyimpanan dataset. |
| `00_dataset.md` | `00_dataset.py` | Analisis karakteristik dataset dan pembuatan JSON dashboard. |
| `01_training_models.md` | `01_training_models.py` | Proses preprocessing, konfigurasi model, dan pelatihan. |
| `02_evaluating_models.md` | `02_evaluating_models.py` | Proses evaluasi model dan perhitungan metrik. |
| `03_top_k.md` | `03_top_k.py` | Seleksi fitur Top-K dan eksperimen klasifikasi. |
| `04_common.md` | `04_common.py` | Seleksi fitur Common CC dan eksperimen klasifikasi. |
| `05_analysis.md` | `05_analysis.py` | Penggabungan hasil dan analisis perbandingan skenario. |

Folder tersebut berisi penjelasan lebih rinci mengenai fungsi, alur kerja, input, output, dan cara menjalankan setiap program.

## 5. Persyaratan Sistem

Program membutuhkan:

- Python 3.10 atau versi yang kompatibel dengan seluruh dependensi.
- pip
- Dataset dalam format RData/RDA dan CSV.
- RAM dan kapasitas penyimpanan yang memadai untuk proses pelatihan model.

### Library Python

Instalasi library dapat dilakukan menggunakan perintah:

```bash
pip install numpy pandas scikit-learn xgboost joblib pyreadr matplotlib
```

## 6. Persiapan Dataset

Dataset utama menggunakan format RData atau RDA.

File default:

```text
5v_cleandf.rdata
```

Target klasifikasi menggunakan kolom `esi` dengan lima kelas, yaitu ESI 1 sampai ESI 5.

Fitur yang digunakan:

- Umur (`age` atau `in_years`).
- Jenis kelamin (`gender` atau `sex`).
- Chief Complaint (`cc_*`).

## 7. Struktur Direktori

```text
project/
│
├── 5v_cleandf.rdata
│
├── 00_split_dataset.py
├── 00_dataset.py
├── 01_training_models.py
├── 02_evaluating_models.py
├── 03_top_k.py
├── 04_common.py
├── 05_analysis.py
│
├── README/
│   ├── 00_split_dataset.md
│   ├── 00_dataset.md
│   ├── 01_training_models.md
│   ├── 02_evaluating_models.md
│   ├── 03_top_k.md
│   ├── 04_common.md
│   └── 05_analysis.md
│
├── dataset/
│   ├── train.csv
│   ├── test.csv
│   └── discarded.csv
│
├── dashboard_data/
│   └── dashboard_data.json
│
├── model/
│   ├── balanced/
│   ├── weight_1.2/
│   ├── weight_1.5/
│   ├── weight_1.7/
│   └── weight_2.0/
│
├── evaluation_results/
│
├── analysis_results/
│   ├── top_k/
│   ├── common_cc/
│   ├── all_cc/
│   └── comparison.csv
│
└── website/
    └── HTML dashboard files
```

Direktori output akan dibuat secara otomatis oleh program ketika proses dijalankan.

## 8. Cara Menjalankan Program

Jalankan seluruh perintah dari direktori utama proyek.

### Tahap 1 — Pembagian Dataset

```bash
python 00_split_dataset.py
```

Melakukan validasi target ESI dan membagi dataset menggunakan stratified split:

- 80% data training.
- 20% data testing.

Random state menggunakan nilai 42 secara default.

Output:

```text
dataset/
├── train.csv
├── test.csv
└── discarded.csv
```

### Tahap 2 — Analisis Dataset untuk Dashboard

```bash
python 00_dataset.py
```

Program menganalisis karakteristik dataset dan menghasilkan ringkasan dalam format JSON.

Informasi yang dihasilkan meliputi:

- Total data original.
- Jumlah missing ESI dan missing age.
- Jumlah data valid dan discarded.
- Jumlah data training dan testing.
- Distribusi ESI pada data original, training, dan testing.
- Jumlah fitur Chief Complaint.
- Ringkasan fitur yang digunakan.

Output:

```text
dashboard_data/
└── dashboard_data.json
```

File JSON tersebut digunakan sebagai sumber data untuk visualisasi dashboard.

### Tahap 3 — Pelatihan Model

```bash
python 01_training_models.py
```

Melatih tiga algoritma menggunakan lima konfigurasi class weight.

Total terdapat 15 konfigurasi model yang dilatih.

Model dan metadata disimpan pada direktori `model/`.

Setiap direktori model berisi:

- `model.joblib`: Model hasil pelatihan beserta pipeline preprocessing.
- `metadata.json`: Informasi model, fitur, target, dan konfigurasi pelatihan.

### Tahap 4 — Evaluasi Model

```bash
python 02_evaluating_models.py
```

Melakukan evaluasi terhadap 15 konfigurasi model menggunakan data testing.

Hasil evaluasi disimpan pada:

```text
evaluation_results/
```

Hasil tersebut mencakup metrik klasifikasi, confusion matrix, dan informasi kesalahan triase.

### Tahap 5 — Eksperimen Top-K CC

```bash
python 03_top_k.py
```

Memilih 20 fitur Chief Complaint dengan frekuensi tertinggi berdasarkan data training.

Ketiga algoritma dilatih kembali menggunakan representasi Top-K CC dengan konfigurasi class weight 1.2.

Output disimpan pada:

```text
analysis_results/top_k/
```

### Tahap 6 — Eksperimen Common CC

```bash
python 04_common.py
```

Menentukan fitur Common CC berdasarkan occurrence percentage pada data training.

Ketiga algoritma kemudian dilatih kembali menggunakan fitur yang memenuhi kriteria Common CC.

Output disimpan pada:

```text
analysis_results/common_cc/
```

### Tahap 7 — Analisis Perbandingan

```bash
python 05_analysis.py
```

Menggabungkan hasil evaluasi dari tiga representasi:

1. All CC.
2. Top-K CC.
3. Common CC.

Hasil perbandingan disimpan pada:

```text
analysis_results/comparison.csv
```

## 9. Visualisasi Hasil melalui Website

Hasil evaluasi dan analisis dapat dilihat melalui halaman HTML yang tersedia di dalam folder `website/`.

Website digunakan sebagai media visualisasi hasil eksperimen sehingga informasi evaluasi dapat diamati melalui tampilan grafis dan ringkasan data.

Informasi yang dapat ditampilkan mencakup:

- Karakteristik dan distribusi dataset.
- Perbandingan performa model.
- Accuracy, precision, recall, dan F1-score.
- AUROC dan ROC Curve.
- Confusion Matrix.
- Analisis undertriage dan overtriage.
- Perbandingan representasi Chief Complaint.

Sumber data dashboard menggunakan file JSON dan hasil evaluasi yang dihasilkan oleh program eksperimen.

Untuk memperbarui ringkasan dataset pada dashboard, jalankan kembali:

```bash
python 00_dataset.py
```

Pastikan file hasil eksperimen dan JSON dashboard tersedia sebelum membuka visualisasi website.

## 10. Evaluasi Model

Evaluasi dilakukan menggunakan beberapa metrik klasifikasi:

| Metrik | Keterangan |
|---|---|
| Accuracy | Ketepatan prediksi secara keseluruhan. |
| Balanced Accuracy | Rata-rata recall setiap kelas. |
| Precision (Macro) | Rata-rata precision seluruh kelas. |
| Recall (Macro) | Rata-rata recall seluruh kelas. |
| F1-Score (Macro) | Rata-rata F1-score seluruh kelas. |
| AUROC (OvR, Macro) | Kemampuan model membedakan kelas menggunakan pendekatan One-vs-Rest. |
| Confusion Matrix | Distribusi prediksi terhadap label aktual. |

Selain metrik klasifikasi, program juga menganalisis:

- **Undertriage:** Prediksi menunjukkan tingkat kegawatan yang lebih rendah dibandingkan label aktual.
- **Overtriage:** Prediksi menunjukkan tingkat kegawatan yang lebih tinggi dibandingkan label aktual.

## 11. Catatan Implementasi

1. Proses pelatihan hanya menggunakan data training.
2. Data testing tidak digunakan dalam pemilihan fitur maupun pelatihan model.
3. Pemilihan fitur Top-K dan Common CC dilakukan berdasarkan data training.
4. Preprocessing numerik menggunakan median imputation dan StandardScaler.
5. Preprocessing kategorikal menggunakan most-frequent imputation dan OneHotEncoder.
6. Tidak menggunakan SMOTE atau oversampling.
7. Model dan metadata disimpan agar eksperimen dapat ditelusuri dan digunakan kembali.
8. Seluruh skenario representasi CC menggunakan konfigurasi class weight 1.2.

## 12. Urutan Eksekusi Keseluruhan

Untuk menjalankan keseluruhan eksperimen dari awal, gunakan urutan berikut:

```bash
python 00_split_dataset.py
python 00_dataset.py
python 01_training_models.py
python 02_evaluating_models.py
python 03_top_k.py
python 04_common.py
python 05_analysis.py
```

Pastikan setiap tahap berhasil diselesaikan sebelum menjalankan tahap berikutnya karena beberapa program membutuhkan file hasil dari tahap sebelumnya.

## 13. Output Akhir

Output utama program meliputi:

- Dataset training dan testing.
- Dataset yang tidak memenuhi kriteria target.
- Ringkasan karakteristik dataset dalam format JSON.
- Model Logistic Regression, Random Forest, dan XGBoost.
- Metadata setiap model.
- Hasil evaluasi seluruh konfigurasi class weight.
- Hasil eksperimen Top-K CC.
- Hasil eksperimen Common CC.
- Tabel perbandingan performa All CC, Top-K CC, dan Common CC.
- Visualisasi hasil eksperimen melalui website berbasis HTML.

**Catatan:** Program ini merupakan implementasi eksperimen penelitian dan bukan sistem diagnosis maupun pengganti keputusan klinis tenaga kesehatan.