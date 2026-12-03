# README --- `02_evaluating_models.py`

## 1. Tujuan Program

`02_evaluating_models.py` digunakan untuk mengevaluasi model klasifikasi ESI
yang telah dilatih oleh `01_training_models.py`.

Tiga model yang dievaluasi adalah:

1. Logistic Regression
2. Random Forest
3. XGBoost

Training pada tahap sebelumnya dilakukan dalam lima skenario class weight:

```text
balanced
weight_1.2
weight_1.5
weight_1.7
weight_2.0
```

Oleh karena itu, tahap evaluasi menjalankan:

```text
5 skenario × 3 model = 15 evaluasi
```

Evaluasi dilakukan menggunakan `dataset/test.csv`.

Program **tidak melakukan training ulang** dan **tidak melakukan fitting
preprocessing pada test data**. Model dan preprocessing yang sudah dilatih
dimuat dari `model/{scenario}/{model}/`.

---

## 2. Struktur Input dan Output

### Input

```text
dataset/
└── test.csv

model/
├── balanced/
│   ├── logistic_regression/
│   ├── random_forest/
│   └── xgboost/
├── weight_1.2/
├── weight_1.5/
├── weight_1.7/
└── weight_2.0/
```

Setiap folder model berisi:

```text
model.joblib
metadata.json
```

### Output

```text
evaluation_results/
├── balanced/
│   ├── logistic_regression/metrics.json
│   ├── random_forest/metrics.json
│   └── xgboost/metrics.json
├── weight_1.2/
│   ├── logistic_regression/metrics.json
│   ├── random_forest/metrics.json
│   └── xgboost/metrics.json
├── weight_1.5/
├── weight_1.7/
├── weight_2.0/
└── comparison.csv
```

`comparison.csv` berisi ringkasan hasil evaluasi seluruh kombinasi skenario
dan model.
---

# 3. Library yang Digunakan

Program menggunakan library berikut:

  -------------------------------------------------------------------------------
  Library                 Bagian yang digunakan           Fungsi utama
  ----------------------- ------------------------------- -----------------------
  `argparse`              `parse_args()`                  Membaca argumen dari
                                                          command line

  `json`                  `load_model_and_metadata()`,    Membaca dan menyimpan
                          `save_model_result()`           metadata/hasil evaluasi
                                                          JSON

  `pathlib.Path`          Hampir seluruh fungsi yang      Mengelola path file dan
                          berhubungan dengan file         folder

  `joblib`                `load_model_and_metadata()`     Memuat model `.joblib`
                                                          hasil training

  `numpy`                 `decode_predictions()`,         Mengubah data menjadi
                          `build_probability_matrix()`,   array dan mengatur
                          `evaluate_one_model()`,         bentuk/urutan data
                          `print_result()`                numerik

  `pandas`                `load_dataframe()`,             Membaca CSV dan membuat
                          `save_comparison()`             tabel perbandingan

  `sklearn.metrics`       `calculate_metrics()`           Menghitung seluruh
                                                          metrik evaluasi
  -------------------------------------------------------------------------------

Library dari `sklearn.metrics` yang digunakan adalah:

``` python
accuracy_score
balanced_accuracy_score
classification_report
confusion_matrix
f1_score
precision_score
recall_score
roc_auc_score
```

------------------------------------------------------------------------

# 4. Logika Program Secara Umum

Alur program:

```text
parse_args()
    ↓
load_dataframe()
    ↓
Loop 5 skenario class weight
    ↓
Loop 3 model
    ↓
load_model_and_metadata()
    ↓
get_metadata_config()
    ↓
Validasi kolom test
    ↓
Ambil X dan y
    ↓
model.predict()
    ↓
decode_predictions()
    ↓
build_probability_matrix()
    ↓
calculate_metrics()
    ↓
save_model_result()
    ↓
print_result()
    ↓
Setelah seluruh 15 kombinasi:
save_comparison()
```

Secara ringkas:

```text
                    test.csv
                       │
       ┌───────────────┼───────────────┐
       ▼               ▼               ▼
   Logistic        Random Forest     XGBoost
       │               │               │
       └───────────────┼───────────────┘
                       │
             dilakukan pada:
 balanced / weight_1.2 / weight_1.5 /
 weight_1.7 / weight_2.0
                       │
                       ▼
                comparison.csv
```

---

# 5. Penjelasan Fungsi per Fungsi

## 5.1 `load_dataframe()`

``` python
def load_dataframe(data_path: Path) -> pd.DataFrame:
```

### Library yang digunakan

-   `pathlib.Path`
-   `pandas`

### Penggunaan library

#### `Path.suffix`

Digunakan untuk memeriksa ekstensi file:

``` python
data_path.suffix.lower()
```

Program hanya menerima file `.csv`.

#### `Path.exists()`

Digunakan untuk memastikan file test dataset benar-benar tersedia:

``` python
data_path.exists()
```

#### `pandas.read_csv()`

Digunakan untuk membaca `test.csv` menjadi `DataFrame`:

``` python
pd.read_csv(data_path)
```

### Logika fungsi

1.  Periksa apakah file berekstensi `.csv`.
2.  Jika bukan `.csv`, program menghentikan proses dengan `ValueError`.
3.  Periksa apakah file benar-benar ada.
4.  Jika tidak ada, program menghasilkan `FileNotFoundError`.
5.  Jika valid, `pd.read_csv()` membaca dataset.
6.  Dataset dikembalikan sebagai `DataFrame`.

### Hasil

``` text
dataset/test.csv
        ↓
pandas.read_csv()
        ↓
DataFrame
```

Fungsi ini **tidak melakukan preprocessing atau perubahan fitur**.

------------------------------------------------------------------------

## 5.2 `load_model_and_metadata()`

``` python
def load_model_and_metadata(model_dir: Path):
```

### Library yang digunakan

-   `pathlib.Path`
-   `joblib`
-   `json`

### Penggunaan library

#### `Path`

Digunakan untuk membentuk lokasi:

``` text
model.joblib
metadata.json
```

dari folder model.

#### `joblib.load()`

Digunakan untuk memuat model hasil training:

``` python
joblib.load(model_path)
```

Model yang dimuat adalah model yang sudah dilatih oleh
`01_training_models.py`.

#### `json.load()`

Digunakan untuk membaca:

``` text
metadata.json
```

Metadata berisi konfigurasi yang diperlukan saat evaluasi, termasuk
target, kelas, dan selected features.

### Logika fungsi

1.  Bentuk path `model.joblib`.
2.  Bentuk path `metadata.json`.
3.  Periksa keberadaan kedua file.
4.  Muat model menggunakan `joblib.load()`.
5.  Buka `metadata.json`.
6.  Baca metadata menggunakan `json.load()`.
7.  Kembalikan:

``` text
model
metadata
```

### Hal penting

Fungsi ini **hanya memuat model**. Tidak ada proses training ulang.

------------------------------------------------------------------------

## 5.3 `get_metadata_config()`

``` python
def get_metadata_config(metadata: dict):
```

### Library yang digunakan

Tidak menggunakan library eksternal secara langsung.

Fungsi ini menggunakan struktur `dict` Python yang berasal dari
`json.load()`.

### Data yang diambil

Dari metadata:

``` python
metadata["target"]["name"]
metadata["target"]["classes"]
metadata["feature_policy"]["selected_features"]
```

Data tersebut digunakan untuk mendapatkan:

``` text
target_col
labels
features
```

### Logika fungsi

1.  Ambil nama target.
2.  Ambil kelas ESI.
3.  Ambil selected features yang digunakan saat training.
4.  Konversi label kelas menjadi integer.
5.  Pastikan `selected_features` tidak kosong.
6.  Jika struktur metadata tidak sesuai, keluarkan `KeyError`.
7.  Kembalikan konfigurasi.

### Contoh hasil

``` text
target_col = "esi"

labels = [1, 2, 3, 4, 5]

features = [
    ...,
    "age",
    ...,
    "cc_..."
]
```

Fungsi ini membuat evaluasi mengikuti konfigurasi yang disimpan oleh
program training.

------------------------------------------------------------------------

## 5.4 `get_xgb_label_mapping()`

``` python
def get_xgb_label_mapping(metadata: dict):
```

### Library yang digunakan

Tidak menggunakan library eksternal secara langsung.

Menggunakan `dict` Python dari metadata.

### Logika fungsi

Fungsi mengambil:

``` python
metadata.get("xgb_label_mapping")
```

Mapping ini diperlukan karena XGBoost dapat menggunakan label internal:

``` text
0 → ESI 1
1 → ESI 2
2 → ESI 3
3 → ESI 4
4 → ESI 5
```

Mapping yang digunakan berasal dari metadata, bukan dibuat ulang oleh
fungsi.

### Alur

``` text
metadata.json
     ↓
xgb_label_mapping
     ↓
internal XGBoost label → label ESI
```

Jika mapping tidak ada, fungsi mengembalikan:

``` python
None
```

------------------------------------------------------------------------

## 5.5 `decode_predictions()`

``` python
def decode_predictions(y_pred, model_name: str, metadata: dict) -> np.ndarray:
```

### Library yang digunakan

-   `numpy`

### Penggunaan `numpy`

Prediksi model diubah menjadi array satu dimensi:

``` python
np.asarray(y_pred).reshape(-1)
```

Kemudian hasil akhirnya dikonversi menjadi integer:

``` python
astype(int)
```

Untuk XGBoost, dibuat `numpy.array()` baru setelah mapping diterapkan.

### Logika fungsi

Ada dua kondisi.

### Logistic Regression dan Random Forest

Model diharapkan menghasilkan label ESI secara langsung.

``` text
prediksi model
    ↓
1, 2, 3, 4, 5
    ↓
langsung digunakan
```

### XGBoost

Jika XGBoost menghasilkan:

``` text
0, 1, 2, 3, 4
```

maka nilai tersebut dikembalikan ke label ESI menggunakan:

``` text
xgb_label_mapping
```

Contoh:

``` text
0 → 1
1 → 2
2 → 3
3 → 4
4 → 5
```

### Hal penting

Mapping ini **bukan threshold ESI 5**.

Fungsi hanya melakukan konversi label internal model ke label ESI yang
digunakan untuk evaluasi.

------------------------------------------------------------------------

## 5.6 `build_probability_matrix()`

``` python
def build_probability_matrix(
    model, X, labels, model_name: str, metadata: dict
):
```

### Library yang digunakan

-   `numpy`

### Penggunaan `numpy`

#### `np.asarray()`

Mengubah hasil `predict_proba()` menjadi array:

``` python
probabilities = np.asarray(model.predict_proba(X))
```

#### `np.asarray(getattr(...))`

Mengambil kelas model sebagai array.

#### `np.column_stack()`

Digunakan untuk menyusun kembali kolom probabilitas sesuai urutan:

``` text
ESI 1
ESI 2
ESI 3
ESI 4
ESI 5
```

### Mengapa fungsi ini diperlukan?

AUROC multiclass menggunakan probabilitas setiap kelas.

`predict()` menghasilkan:

``` text
kelas prediksi
```

sedangkan:

``` python
predict_proba()
```

menghasilkan:

``` text
probabilitas setiap kelas
```

Contoh:

``` text
ESI 1   ESI 2   ESI 3   ESI 4   ESI 5
0.10    0.20    0.50    0.15    0.05
```

### Logika fungsi

1.  Pastikan model memiliki `predict_proba()`.
2.  Jalankan:

``` python
model.predict_proba(X)
```

3.  Periksa bentuk array probabilitas.
4.  Ambil urutan kelas dari `classes_`.
5.  Untuk XGBoost:
    -   ambil `xgb_label_mapping`;
    -   cocokkan setiap kolom probabilitas dengan internal label;
    -   ubah internal label menjadi ESI;
    -   susun ulang kolom sesuai urutan ESI 1--5.
6.  Untuk Logistic Regression dan Random Forest:
    -   gunakan `classes_` model;
    -   cocokkan setiap kolom dengan label ESI;
    -   susun ulang sesuai urutan ESI 1--5.
7.  Pastikan semua kelas ESI memiliki probabilitas.
8.  Kembalikan probability matrix.

### Hasil

Fungsi menghasilkan matrix:

``` text
              ESI 1   ESI 2   ESI 3   ESI 4   ESI 5
pasien 1       p11     p12     p13     p14     p15
pasien 2       p21     p22     p23     p24     p25
...
```

Matrix ini digunakan khususnya untuk perhitungan AUROC.

------------------------------------------------------------------------

## 5.7 `calculate_metrics()`

``` python
def calculate_metrics(y_true, y_pred, probabilities, labels):
```

### Library yang digunakan

`sklearn.metrics`:

-   `accuracy_score`
-   `balanced_accuracy_score`
-   `precision_score`
-   `recall_score`
-   `f1_score`
-   `confusion_matrix`
-   `roc_auc_score`
-   `classification_report`

### Logika fungsi

Fungsi menerima:

``` text
y_true
y_pred
probabilities
labels
```

dari data test dan hasil prediksi.

### 1. Accuracy

``` python
accuracy_score(y_true, y_pred)
```

Menghitung proporsi prediksi yang sama dengan label aktual.

``` text
jumlah prediksi benar
─────────────────────
jumlah seluruh data
```

------------------------------------------------------------------------

### 2. Balanced Accuracy

``` python
balanced_accuracy_score(y_true, y_pred)
```

Menghitung rata-rata recall antar kelas.

Digunakan sebagai metrik tambahan untuk melihat performa dengan
mempertimbangkan masing-masing kelas.

------------------------------------------------------------------------

### 3. Precision Macro

``` python
precision_score(
    y_true,
    y_pred,
    labels=labels,
    average="macro",
    zero_division=0
)
```

Precision dihitung untuk masing-masing kelas ESI terlebih dahulu,
kemudian dirata-ratakan secara macro.

`zero_division=0` digunakan agar pembagian dengan nol tidak menyebabkan
error ketika suatu kondisi metrik tidak dapat dihitung.

------------------------------------------------------------------------

### 4. Recall Macro

``` python
recall_score(
    y_true,
    y_pred,
    labels=labels,
    average="macro",
    zero_division=0
)
```

Recall dihitung untuk setiap kelas ESI, kemudian dirata-ratakan secara
macro.

------------------------------------------------------------------------

### 5. F1 Macro

``` python
f1_score(
    y_true,
    y_pred,
    labels=labels,
    average="macro",
    zero_division=0
)
```

F1 dihitung per kelas, kemudian dirata-ratakan secara macro.

------------------------------------------------------------------------

### 6. Confusion Matrix

``` python
confusion_matrix(
    y_true,
    y_pred,
    labels=labels
)
```

Menghasilkan matriks hubungan antara:

``` text
label aktual
vs.
label prediksi
```

Urutan kelas ditetapkan menggunakan:

``` text
[1, 2, 3, 4, 5]
```

sehingga posisi baris dan kolom konsisten antar model.

------------------------------------------------------------------------

### 7. AUROC

``` python
roc_auc_score(
    y_true,
    probabilities,
    labels=labels,
    multi_class="ovr",
    average="macro"
)
```

Program menggunakan:

``` text
One-vs-Rest (OvR)
```

untuk klasifikasi multiclass dan menggunakan:

``` text
macro average
```

Probabilitas yang digunakan berasal dari `build_probability_matrix()`
sehingga urutan probabilitas telah disesuaikan dengan kelas ESI 1--5.

------------------------------------------------------------------------

### 8. Classification Report

``` python
classification_report(
    y_true,
    y_pred,
    labels=labels,
    zero_division=0,
    output_dict=True
)
```

Menghasilkan detail metrik klasifikasi per kelas dalam bentuk
dictionary.

`output_dict=True` digunakan agar hasil dapat dimasukkan ke JSON.

### Hasil fungsi

Fungsi mengembalikan dictionary:

``` text
metrics
├── accuracy
├── balanced_accuracy
├── precision_macro
├── recall_macro
├── f1_macro
├── auroc_ovr_macro
├── confusion_matrix
└── classification_report
```

------------------------------------------------------------------------

## 5.8 `evaluate_one_model()`

``` python
def evaluate_one_model(
    model_name: str,
    model_dir: Path,
    df_test: pd.DataFrame,
):
```

### Library yang digunakan

-   `pathlib.Path`
-   `pandas`
-   `numpy`
-   fungsi internal program

### Logika fungsi

Fungsi ini merupakan proses evaluasi lengkap untuk **satu model**.

Urutannya:

``` text
load_model_and_metadata()
        ↓
get_metadata_config()
        ↓
validasi kolom
        ↓
filter target ESI valid
        ↓
ambil X dan y
        ↓
model.predict()
        ↓
decode_predictions()
        ↓
build_probability_matrix()
        ↓
calculate_metrics()
        ↓
return hasil
```

### Detail

#### 1. Memuat model dan metadata

``` python
model, metadata = load_model_and_metadata(model_dir)
```

#### 2. Membaca konfigurasi

``` python
target_col, labels, features = get_metadata_config(metadata)
```

#### 3. Memeriksa kolom

Program memastikan seluruh kolom target dan feature tersedia di
`test.csv`.

#### 4. Menyiapkan target

Target diubah menjadi numerik:

``` python
pd.to_numeric(..., errors="coerce")
```

Kemudian hanya baris dengan label ESI yang termasuk:

``` text
[1, 2, 3, 4, 5]
```

yang digunakan.

#### 5. Membentuk X dan y

``` text
X = selected features
y_true = target ESI
```

#### 6. Prediksi

``` python
model.predict(X)
```

Tidak ada training.

#### 7. Decode prediksi

Untuk XGBoost, label internal dikembalikan ke label ESI.

#### 8. Ambil probabilitas

``` python
model.predict_proba(X)
```

Probabilitas digunakan untuk AUROC.

#### 9. Hitung metrik

Semua metrik dihitung melalui:

``` python
calculate_metrics()
```

#### 10. Return hasil

Selain metrik, hasil juga menyimpan:

``` text
model
model_type
jumlah data test
target
labels
features
evaluation_policy
metrics
```

------------------------------------------------------------------------

## 5.9 `save_model_result()`

```python
def save_model_result(result: dict, output_dir: Path):
```

Hasil evaluasi disimpan berdasarkan skenario dan nama model.

Contoh:

```text
evaluation_results/
└── weight_1.2/
    └── logistic_regression/
        └── metrics.json
```

Struktur ini memastikan hasil dari skenario berbeda tidak saling menimpa.

Isi `metrics.json` mencatat setidaknya informasi model, skenario,
jumlah data test, konfigurasi evaluasi, dan metrik hasil evaluasi.

---

## 5.10 `save_comparison()`

```python
def save_comparison(results: list, output_dir: Path):
```

Fungsi ini menggabungkan hasil evaluasi seluruh kombinasi menjadi satu
tabel.

Karena terdapat lima skenario dan tiga model, tabel memuat hingga:

```text
5 × 3 = 15 baris
```

Kolom utama mencakup:

```text
scenario
model
test_rows
accuracy
balanced_accuracy
precision_macro
recall_macro
f1_macro
auroc_ovr_macro
```

Hasil akhirnya:

```text
evaluation_results/comparison.csv
```

`metrics.json` tetap digunakan untuk menyimpan detail setiap kombinasi,
sedangkan `comparison.csv` digunakan untuk perbandingan ringkas.

---

## 5.11 `print_result()`

``` python
def print_result(result: dict):
```

### Library yang digunakan

-   `numpy`

### Penggunaan `numpy`

Confusion matrix yang tersimpan sebagai list dikonversi kembali menjadi
array agar tampil dalam format matriks:

``` python
np.array(metrics["confusion_matrix"])
```

### Logika fungsi

Fungsi menampilkan ringkasan evaluasi satu model ke terminal:

``` text
Rows evaluated
Accuracy
Balanced Accuracy
Precision Macro
Recall Macro
F1 Macro
AUROC
Confusion Matrix
```

Fungsi ini **hanya untuk output terminal** dan tidak mengubah hasil
evaluasi.

------------------------------------------------------------------------

## 5.12 `parse_args()`

``` python
def parse_args():
```

### Library yang digunakan

-   `argparse`
-   `pathlib.Path`

### Penggunaan `argparse`

Digunakan agar path dataset, model, dan output dapat diubah melalui
command line.

Argumen yang tersedia:

``` text
--test-path
--model-dir
--output-dir
```

### Nilai default

``` text
--test-path
dataset/test.csv

--model-dir
model/

--output-dir
evaluation_results/
```

### Logika fungsi

1.  Membuat `ArgumentParser`.
2.  Mendaftarkan tiga argumen.
3.  Membaca argumen dari command line.
4.  Mengembalikan object `args`.

------------------------------------------------------------------------

## 5.13 `main()`

```python
def main():
```

`main()` mengendalikan seluruh proses evaluasi.

### Tahap 1 — Membaca test dataset

```python
df_test = load_dataframe(args.test_path)
```

### Tahap 2 — Membuat output directory

Folder output dibuat jika belum tersedia.

### Tahap 3 — Evaluasi seluruh skenario dan model

Program melakukan loop:

```text
balanced
weight_1.2
weight_1.5
weight_1.7
weight_2.0
```

dan untuk setiap skenario:

```text
logistic_regression
random_forest
xgboost
```

Setiap kombinasi diproses melalui:

```text
evaluate_one_model()
        ↓
save_model_result()
        ↓
print_result()
```

### Tahap 4 — Membuat comparison

Setelah seluruh kombinasi berhasil dievaluasi:

```python
save_comparison(results, args.output_dir)
```

### Tahap 5 — Menangani error

Jika satu kombinasi gagal, program mencatat error dan tetap mencoba
kombinasi berikutnya.

Setelah seluruh loop selesai:

- jika semua berhasil → proses selesai;
- jika sebagian gagal → `RuntimeError`;
- jika tidak ada yang berhasil → `RuntimeError`.

Dengan demikian, hasil akhir tidak dianggap lengkap apabila ada kombinasi
skenario/model yang gagal dievaluasi.

---

# 6. Fungsi `if __name__ == "__main__"`

``` python
if __name__ == "__main__":
    main()
```

Bagian ini memastikan `main()` dijalankan ketika file:

``` text
02_evaluating_models.py
```

dijalankan secara langsung.

------------------------------------------------------------------------

# 7. Ringkasan Library per Fungsi

  ------------------------------------------------------------------------------
  Fungsi                         Library utama           Kegunaan library
  ------------------------------ ----------------------- -----------------------
  `load_dataframe()`             `pathlib`, `pandas`     Validasi path dan
                                                         membaca CSV

  `load_model_and_metadata()`    `pathlib`, `joblib`,    Memuat model dan
                                 `json`                  metadata

  `get_metadata_config()`        Python `dict`           Mengambil konfigurasi
                                                         dari metadata

  `get_xgb_label_mapping()`      Python `dict`           Mengambil mapping label
                                                         XGBoost

  `decode_predictions()`         `numpy`                 Mengubah hasil prediksi
                                                         menjadi label ESI

  `build_probability_matrix()`   `numpy`                 Mengatur probability
                                                         matrix untuk AUROC

  `calculate_metrics()`          `sklearn.metrics`       Menghitung seluruh
                                                         metrik evaluasi

  `evaluate_one_model()`         `pandas`, `numpy` +     Menjalankan evaluasi
                                 fungsi internal         satu model

  `save_model_result()`          `pathlib`, `json`       Menyimpan hasil detail
                                                         model

  `save_comparison()`            `pandas`, `pathlib`     Membuat tabel
                                                         perbandingan

  `print_result()`               `numpy`                 Menampilkan hasil ke
                                                         terminal

  `parse_args()`                 `argparse`, `pathlib`   Membaca konfigurasi
                                                         dari command line

  `main()`                       fungsi internal +       Mengatur seluruh alur
                                 `pathlib`               evaluasi
  ------------------------------------------------------------------------------

------------------------------------------------------------------------

# 8. Cara Menjalankan

Dengan struktur project:

```text
project/
├── 02_evaluating_models.py
├── dataset/
│   └── test.csv
├── model/
│   ├── balanced/
│   ├── weight_1.2/
│   ├── weight_1.5/
│   ├── weight_1.7/
│   └── weight_2.0/
└── ...
```

jalankan:

```bash
python 02_evaluating_models.py
```

Atau dengan path sendiri:

```bash
python 02_evaluating_models.py \
    --test-path dataset/test.csv \
    --model-dir model \
    --output-dir evaluation_results
```

---

# 9. Output Evaluasi

Untuk setiap kombinasi skenario dan model, program menghasilkan
`metrics.json`.

Contoh:

```text
evaluation_results/
└── weight_1.2/
    ├── logistic_regression/
    │   └── metrics.json
    ├── random_forest/
    │   └── metrics.json
    └── xgboost/
        └── metrics.json
```

Selain itu, seluruh hasil diringkas dalam:

```text
evaluation_results/comparison.csv
```

Sehingga hasil evaluasi dapat digunakan untuk memilih skenario class weight
yang akan digunakan pada eksperimen lanjutan.

---

# 10. Hal yang Tidak Dilakukan oleh Program

Program ini hanya melakukan evaluasi terhadap model yang sudah dilatih.

Program tidak:

-   melakukan training ulang;
-   melakukan `fit()` preprocessing pada `test.csv`;
-   melakukan SMOTE/oversampling;
-   melakukan tuning hyperparameter;
-   melakukan threshold khusus ESI 5;
-   mengubah label ESI berdasarkan probabilitas tertentu;
-   mencampurkan data training dengan data test.

Untuk XGBoost, konversi label melalui `xgb_label_mapping` hanya
digunakan untuk menyamakan label internal model dengan label ESI 1--5.

------------------------------------------------------------------------

# 11. Hubungan dengan Program Sebelumnya

Pipeline yang terkait dengan tahap evaluasi:

```text
00_split_dataset.py
        │
        ├── dataset/train.csv
        └── dataset/test.csv
                │
                ├──────────────→ 01_training_models.py
                │                         │
                │                         ▼
                │                    model/{scenario}/{model}/
                │                         │
                └─────────────────────────┘
                                          ▼
                              02_evaluating_models.py
                                          │
                                          ▼
                              evaluation_results/
                                          │
                         ┌────────────────┴────────────────┐
                         ▼                                 ▼
                    03_top_k.py                       04_common.py
                         │                                 │
                         └────────────────┬────────────────┘
                                          ▼
                                    05_analysis.py
```

Tahap `02` menggunakan `test.csv` sebagai data pengujian dan mengevaluasi
seluruh model hasil tahap `01`.

Hasil evaluasi class weight digunakan sebagai dasar pemilihan skenario
untuk eksperimen lanjutan. Dalam pipeline saat ini, `weight_1.2` digunakan
sebagai skenario class weight pada:

- `03_top_k.py`;
- `04_common.py`;
- `05_analysis.py`.

Dengan demikian, `02_evaluating_models.py` merupakan tahap pembanding
class-weight sebelum eksperimen feature selection lanjutan.
