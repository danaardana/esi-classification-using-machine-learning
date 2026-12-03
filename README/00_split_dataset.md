# README — `00_dataset_v00.py`

## 1. Deskripsi

`00_dataset_v00.py` merupakan tahap awal dalam pipeline penelitian untuk menyiapkan dataset klasifikasi **Emergency Severity Index (ESI)**.

Script ini bertanggung jawab untuk:

1. Membaca dataset utama dalam format RData.
2. Memvalidasi target `esi`.
3. Memisahkan data ESI valid dan data yang tidak valid.
4. Membagi data valid secara **stratified** menjadi:
   - 80% training
   - 20% testing
5. Menyimpan hasil split ke dalam file CSV.
6. Menyimpan baris dengan ESI tidak valid untuk kebutuhan audit.

Script ini **belum melakukan feature selection maupun preprocessing model**. Kedua proses tersebut dilakukan pada tahap `01_training_models.py`.

---

## 2. Posisi dalam Pipeline

`00_dataset_v00.py` merupakan tahap pertama:

```text
00_dataset_v00.py
        │
        ├── dataset/train.csv
        ├── dataset/test.csv
        └── dataset/discarded.csv
                │
                ▼
       01_training_models.py
                │
                ▼
              model/
                │
                ▼
       02_evaluating_models.py
                │
                ▼
       evaluation_results/
                │
                ▼
          05_analysis.py
                │
                ▼
         analysis_results/
```

Dengan demikian, script `00` bertugas menyiapkan **pemisahan data**, bukan membangun model.

---

## 3. Input

Default input:

```text
5v_cleandf.rdata
```

Script juga menerima file:

```text
.rdata
.rda
```

File harus berisi setidaknya satu object berbentuk `pandas.DataFrame`.

Kolom target yang wajib tersedia adalah:

```text
esi
```

---

## 4. Output

Default output berada pada:

```text
dataset/
```

Struktur:

```text
dataset/
├── train.csv
├── test.csv
└── discarded.csv
```

### `train.csv`

Berisi:

```text
80%
```

dari data ESI valid.

File ini digunakan oleh:

```text
01_training_models.py
```

sebagai data training.

### `test.csv`

Berisi:

```text
20%
```

dari data ESI valid.

File ini tidak digunakan pada tahap training dan disimpan untuk evaluasi final oleh:

```text
02_evaluating_models.py
```

### `discarded.csv`

Berisi baris yang tidak memenuhi kriteria ESI valid.

File ini disimpan agar data yang dikeluarkan dari proses training/testing tetap dapat diaudit.

---

## 5. Target ESI

Target klasifikasi adalah:

```text
esi
```

dengan kelas valid:

```text
1
2
3
4
5
```

Script mempertahankan ESI sebagai **multiclass 1–5**.

Tidak dilakukan penggabungan kelas menjadi binary atau pengurangan menjadi beberapa kategori.

---

## 6. Validasi Target

Sebelum melakukan train-test split, script memeriksa nilai pada kolom:

```text
esi
```

Nilai ESI dikonversi secara numerik menggunakan:

```text
pd.to_numeric(..., errors="coerce")
```

Data dianggap valid jika nilai ESI termasuk:

```text
[1, 2, 3, 4, 5]
```

Data akan masuk ke `discarded.csv` apabila:

1. Nilai ESI kosong/tidak dapat dikonversi menjadi numerik.
2. Nilai ESI berada di luar rentang 1–5.

---

## 7. Alasan Data Discarded

Setiap baris yang dibuang diberikan informasi pada kolom:

```text
discard_reason
```

Terdapat dua alasan:

```text
missing_or_invalid_esi
```

untuk ESI yang kosong atau tidak valid secara numerik.

Dan:

```text
esi_outside_1_to_5
```

untuk nilai ESI di luar rentang:

```text
1–5
```

Dengan demikian, `discarded.csv` dapat digunakan untuk mengetahui alasan setiap baris tidak masuk ke dataset valid.

---

## 8. Stratified Train-Test Split

Setelah data ESI valid diperoleh, dataset dibagi menggunakan:

```text
train_test_split()
```

dengan konfigurasi:

```text
train = 80%
test  = 20%
```

dan:

```text
stratify = df["esi"]
```

Artinya, pembagian dilakukan dengan mempertahankan distribusi kelas ESI pada training dan testing sedekat mungkin dengan distribusi pada dataset valid.

Secara konseptual:

```text
Dataset Valid
     │
     ├───────────────┐
     │               │
     ▼               ▼
 Training          Testing
   80%               20%
     │               │
     │               │
     ▼               ▼
  train.csv       test.csv
```

---

## 9. Random State

Default random state:

```text
42
```

Nilai tersebut digunakan untuk membuat proses pembagian data dapat direproduksi.

Script juga menyediakan argumen:

```bash
--random-state
```

sehingga random state dapat diubah apabila diperlukan.

---

## 10. Tidak Ada SMOTE atau Oversampling

Tahap `00` tidak melakukan:

```text
SMOTE
oversampling
undersampling
```

Data hanya dibersihkan berdasarkan validitas target ESI, kemudian dibagi menjadi training dan testing.

Penanganan ketidakseimbangan kelas dilakukan pada tahap training model melalui strategi **class weighting**, bukan pada tahap split dataset.

---

## 11. Tidak Ada Feature Selection

Script ini tidak memilih fitur tertentu untuk model.

Tidak ada proses seperti:

```text
demographic selection
age selection
chief complaint selection
Top-K Chief Complaint
Common Chief Complaint
```

seluruh feature selection dilakukan setelah dataset sudah dipisahkan, yaitu pada:

```text
01_training_models.py
```

Eksperimen Top-K dan Common Chief Complaint dilakukan lebih lanjut pada:

```text
03_top_k.py
04_common.py
```

---

## 12. Tidak Ada Imputation atau Scaling

Pada tahap `00`, script tidak melakukan:

```text
missing value imputation
standardization
scaling
one-hot encoding
```

Proses preprocessing model dilakukan pada tahap training.

Dengan demikian, tahap `00` hanya bertanggung jawab terhadap **validasi target dan pembagian dataset**.

---

## 13. Menghindari Data Leakage

Salah satu prinsip utama tahap ini adalah memisahkan training dan testing sebelum proses preprocessing dan training model.

Alurnya:

```text
Dataset utama
      │
      ▼
Validasi ESI
      │
      ▼
Dataset valid
      │
      ├──────────────┐
      ▼              ▼
   TRAIN            TEST
    80%              20%
      │                │
      ▼                │
Preprocessing           │
dan training            │
      │                │
      └───────┐        │
              ▼        ▼
             Model ← Test
                    untuk evaluasi
```

`test.csv` dipertahankan terpisah dan tidak digunakan untuk fitting preprocessing maupun model pada `01_training_models.py`.

---

## 14. Library yang Digunakan

### `argparse`

Digunakan untuk menerima parameter dari command line:

```text
--data-path
--output-dir
--random-state
```

### `pathlib`

Digunakan untuk pengelolaan path file dan folder.

### `pandas`

Digunakan untuk:

- membaca dan memproses DataFrame
- validasi target
- membuat dataset training/testing
- menghitung distribusi ESI
- menyimpan hasil sebagai CSV

### `pyreadr`

Digunakan untuk membaca file:

```text
.rdata
.rda
```

dan mengambil object yang berbentuk `DataFrame`.

### `scikit-learn`

Digunakan untuk:

```text
train_test_split()
```

dengan stratifikasi berdasarkan target ESI.

---

## 15. Fungsi-Fungsi Utama

### `load_dataframe()`

Bertugas membaca dataset utama.

Proses:

```text
Path dataset
      ↓
Validasi file exists
      ↓
Validasi ekstensi .rdata/.rda
      ↓
pyreadr.read_r()
      ↓
Cari object DataFrame
      ↓
Return DataFrame
```

Jika tidak ditemukan DataFrame pada file RData, script akan menghasilkan error.

---

### `validate_target()`

Bertugas memisahkan:

```text
valid_df
discarded_df
```

Berdasarkan nilai `esi`.

Data valid:

```text
ESI 1–5
```

Data discarded:

```text
missing/invalid ESI
atau
ESI di luar 1–5
```

Fungsi juga menambahkan:

```text
discard_reason
```

pada data discarded.

---

### `print_distribution()`

Menampilkan distribusi ESI dalam bentuk:

```text
Count
Percentage
```

untuk:

- full dataset
- training set
- testing set

Distribusi ditampilkan untuk seluruh kelas:

```text
ESI 1
ESI 2
ESI 3
ESI 4
ESI 5
```

---

### `main()`

Mengatur seluruh proses:

```text
1. Parse argument
2. Load dataset
3. Validate target
4. Print distribusi dataset
5. Stratified 80:20 split
6. Validasi jumlah baris
7. Save train.csv
8. Save test.csv
9. Save discarded.csv
10. Print report
```

---

## 16. Validasi Hasil Split

Setelah proses split, script memastikan:

```text
jumlah train + jumlah test
=
jumlah dataset valid
```

Jika tidak sama, script menghasilkan `RuntimeError`.

Hal ini memastikan tidak ada baris valid yang hilang akibat proses split.

---

## 17. Command Line Arguments

Script menyediakan tiga parameter.

### `--data-path`

Menentukan lokasi dataset RData.

Default:

```text
5v_cleandf.rdata
```

Contoh:

```bash
python 00_dataset_v00.py \
    --data-path 5v_cleandf.rdata
```

---

### `--output-dir`

Menentukan folder output.

Default:

```text
dataset
```

Contoh:

```bash
python 00_dataset_v00.py \
    --output-dir dataset
```

---

### `--random-state`

Menentukan random seed.

Default:

```text
42
```

Contoh:

```bash
python 00_dataset_v00.py \
    --random-state 42
```

Ketiga parameter dapat digunakan sekaligus:

```bash
python 00_dataset_v00.py \
    --data-path 5v_cleandf.rdata \
    --output-dir dataset \
    --random-state 42
```

---

## 18. Cara Menjalankan

Pastikan struktur awal kurang lebih:

```text
project/
├── 00_dataset_v00.py
├── 5v_cleandf.rdata
└── ...
```

Kemudian jalankan:

```bash
python 00_dataset_v00.py
```

Jika berhasil, akan terbentuk:

```text
dataset/
├── train.csv
├── test.csv
└── discarded.csv
```

---

## 19. Contoh Output Terminal

Script menampilkan konfigurasi awal seperti:

```text
================================================================
00 — SPLIT DATASET
================================================================
[CONFIG] Dataset      : 5v_cleandf.rdata
[CONFIG] Train        : 80%
[CONFIG] Test         : 20%
[CONFIG] Stratified   : True
[CONFIG] Random state : 42
[CONFIG] Target       : esi
[CONFIG] ESI classes  : [1, 2, 3, 4, 5]
```

Kemudian menampilkan jumlah:

```text
Original rows
Original columns
Valid rows
Discarded rows
```

dan distribusi ESI.

Pada akhir proses ditampilkan lokasi:

```text
[OK] dataset/train.csv
[OK] dataset/test.csv
[OK] dataset/discarded.csv
```

---

## 20. Hubungan dengan `01_training_models.py`

`00_dataset_v00.py` dan `01_training_models.py` memiliki tanggung jawab yang berbeda.

### Tahap 00

Fokus:

```text
Dataset preparation
+
Target validation
+
Train-test split
```

### Tahap 01

Fokus:

```text
Feature selection
+
Preprocessing
+
Model training
```

Dengan demikian:

```text
00
│
├── validasi ESI
└── split train/test
        │
        ▼
01
│
├── feature selection
├── preprocessing
└── model training
```

---

## 21. Hubungan dengan `02_evaluating_models.py`

`02_evaluating_models.py` menggunakan:

```text
dataset/test.csv
```

sebagai data evaluasi.

Dengan demikian, data test yang dibuat pada tahap `00` harus tetap dipertahankan terpisah dari proses training.

Alurnya:

```text
00_dataset_v00.py
        │
        ├── train.csv ──→ 01_training_models.py
        │                       │
        │                       ▼
        │                     model/
        │
        └── test.csv ─────────→ 02_evaluating_models.py
```

---

## 22. Hubungan dengan Script Eksperimen dan Analisis

`03_top_k.py` dan `04_common.py` menggunakan data training dan testing untuk eksperimen feature selection lanjutan. `05_analysis.py` kemudian membandingkan hasil eksperimen yang sudah tersimpan.

Contohnya:

```text
Top-K Chief Complaints
Common Chief Complaints
Undertriage
Overtriage
```

Tahap `00` sendiri tidak melakukan analisis tersebut.

---

## 23. Ringkasan Metodologi

Tahap `00` dapat diringkas sebagai:

```text
Dataset RData
      │
      ▼
Load DataFrame
      │
      ▼
Validasi target ESI
      │
      ├───────────────┐
      │               │
      ▼               ▼
ESI valid         ESI invalid
1–5                   │
      │               ▼
      │        discarded.csv
      │
      ▼
Stratified Split
      │
      ├───────────────┐
      ▼               ▼
  Train 80%        Test 20%
      │               │
      ▼               ▼
 train.csv         test.csv
```

Karakteristik utama tahap ini:

```text
Target              : ESI 1–5
Train                : 80%
Test                 : 20%
Split                : Stratified
Random state         : 42
SMOTE                : Tidak
Oversampling         : Tidak
Feature selection    : Tidak
Imputation           : Tidak
Scaling              : Tidak
```

---

## 24. Pipeline Lengkap Penelitian

Secara keseluruhan, pipeline penelitian terdiri dari enam tahap:

```text
00_split_dataset.py
        │
        ▼
01_training_models.py
        │
        ▼
02_evaluating_models.py
        │
        ├───────────────┐
        ▼               ▼
03_top_k.py       04_common.py
        │               │
        └───────┬───────┘
                ▼
05_analysis.py
```

Tahap `00` menghasilkan `train.csv` dan `test.csv` yang menjadi dasar
untuk seluruh eksperimen berikutnya.

### Pembagian tanggung jawab

```text
00 — Split Dataset
│
├── Load RData
├── Validasi ESI
└── Stratified 80:20 split
        │
        ├── train.csv
        └── test.csv

01 — Class Weight Training
│
├── Balanced
├── Weight 1.2
├── Weight 1.5
├── Weight 1.7
└── Weight 2.0
        │
        ▼
02 — Class Weight Evaluation
│
└── Evaluasi 5 skenario × 3 model
        │
        ├── Weight 1.2 → baseline eksperimen lanjutan
        │
        ├── 03 — Top-K CC
        └── 04 — Common CC
                │
                ▼
05 — Final Analysis
```

Dengan demikian, `00_split_dataset.py` tetap menjadi fondasi pembagian
data dan tidak melakukan training, feature selection, atau evaluasi model.
