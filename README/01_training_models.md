# README — `01_training_models.py`

## 1. Deskripsi

`01_training_models.py` merupakan script untuk melakukan **training tiga model klasifikasi ESI (Emergency Severity Index)** menggunakan data training hasil dari `00_split_dataset.py`.

Tiga model yang dilatih adalah:

1. Logistic Regression
2. Random Forest
3. XGBoost

Script ini menggunakan representasi fitur utama:

- Demographic: `gender` / `sex`
- Age: `age` / `in_years`
- Chief Complaint: seluruh fitur dengan prefix `cc_`
- Target: `esi` dengan kelas 1–5

Sesuai implementasi script, `test.csv` tidak digunakan pada tahap training. Evaluasi final dilakukan oleh `02_evaluating_models.py`.

---

## 2. Posisi dalam Pipeline

Urutan pipeline penelitian:

```text
00_split_dataset.py
        │
        ├── dataset/train.csv
        └── dataset/test.csv
                │
                ▼
01_training_models.py
        │
        ├── balanced
        ├── weight_1.2
        ├── weight_1.5
        ├── weight_1.7
        └── weight_2.0
                │
                ▼
02_evaluating_models.py
                │
                ▼
03_top_k.py ─────┐
04_common.py ────┤
                 ▼
05_analysis.py
```

Script `01_training_models.py` merupakan tahap training untuk
membandingkan beberapa skenario penanganan class imbalance pada tiga model
klasifikasi ESI.
---

## 3. Input

Default input yang digunakan script:

```text
dataset/train.csv
```

Dataset training harus sudah tersedia sebelum script dijalankan.

`train.csv` merupakan hasil **80% stratified split** dari `00_split_dataset.py`.

Script tidak membaca:

```text
dataset/test.csv
```

Data test digunakan pada tahap evaluasi melalui `02_evaluating_models.py`.

---

## 4. Output

Output utama disimpan pada folder:

```text
model/
```

Karena training dilakukan pada beberapa skenario class weight, struktur
output dibedakan berdasarkan skenario:

```text
model/
├── balanced/
│   ├── logistic_regression/
│   │   ├── model.joblib
│   │   └── metadata.json
│   ├── random_forest/
│   └── xgboost/
├── weight_1.2/
│   ├── logistic_regression/
│   ├── random_forest/
│   └── xgboost/
├── weight_1.5/
├── weight_1.7/
└── weight_2.0/
```

Setiap kombinasi skenario dan model menghasilkan:

- `model.joblib` — pipeline preprocessing + classifier yang sudah dilatih.
- `metadata.json` — konfigurasi, fitur, strategi weighting, parameter model,
  distribusi kelas, dan informasi lain yang diperlukan untuk evaluasi.

Dengan demikian, terdapat **5 skenario × 3 model = 15 model** yang dilatih
pada tahap ini.
---

## 5. Feature Policy

Script menggunakan kebijakan pemilihan fitur:

```text
demographic + age + chief complaint
```

### 5.1 Demographic

Kolom yang dicari:

```text
gender
sex
```

Jika tersedia, kolom tersebut dimasukkan sebagai fitur.

### 5.2 Age

Kolom yang dicari:

```text
age
in_years
```

Jika tersedia, kolom tersebut dimasukkan sebagai fitur.

### 5.3 Chief Complaint

Seluruh kolom yang memiliki prefix:

```text
cc_
```

akan dipertimbangkan sebagai fitur.

Contoh:

```text
cc_chest_pain
cc_headache
cc_fever
cc_abdominal_pain
```

### 5.4 Target

Target klasifikasi adalah:

```text
esi
```

dengan kelas:

```text
1, 2, 3, 4, 5
```

---

## 6. Fitur yang Tidak Digunakan

`select_features()` secara eksplisit menghindari fitur yang berpotensi merepresentasikan informasi setelah atau di luar tahap pre-triase.

Beberapa kelompok yang dikecualikan antara lain:

```text
meds_
medication
drug
lab_
imaging_
radiology
result_
dispo
disposition
admit
discharge
after_
post_
outcome
icd_final
final_diagnosis
wait_minutes
wait_time
ed_los
los_minutes
```

Selain itu, kolom target `esi` tidak dimasukkan ke dalam `X`.

Dengan demikian, training menggunakan fitur yang sesuai dengan feature policy:

```text
Demographic + Age + Chief Complaint
```

---

## 7. Library yang Digunakan

### `pandas`

Digunakan untuk:

- membaca `train.csv`
- memproses DataFrame
- memilih fitur
- memproses target
- menghitung distribusi kelas

### `numpy`

Digunakan untuk:

- menangani nilai `inf` dan `-inf`
- mendeteksi kondisi nilai yang tidak dapat diproses

### `scikit-learn`

Digunakan untuk:

- preprocessing
- pipeline
- Logistic Regression
- Random Forest
- imputasi missing value
- standardisasi
- One-Hot Encoding
- class weighting
- sample weighting

### `xgboost`

Digunakan untuk membangun model XGBoost multiclass.

### `joblib`

Digunakan untuk menyimpan pipeline model yang telah dilatih.

### `json`

Digunakan untuk menyimpan metadata training.

### `pathlib`

Digunakan untuk pengelolaan path file dan folder.

---

## 8. Fungsi-Fungsi Utama

### `load_training_data()`

Membaca dataset training dari:

```text
dataset/train.csv
```

Fungsi juga memastikan kolom target:

```text
esi
```

tersedia.

Jika dataset tidak ditemukan, script memberikan pesan agar `00_split_dataset.py` dijalankan terlebih dahulu.

---

### `select_features()`

Menentukan fitur berdasarkan feature policy.

Yang dipilih:

```text
gender / sex
age / in_years
cc_*
```

Yang dikecualikan:

```text
target
informasi diagnosis akhir
laboratorium
imaging
medication
disposition
outcome
waiting time
dan fitur pascatriase lainnya
```

Fungsi ini tidak melakukan pemilihan Top-K atau Common Chief Complaint.

Eksperimen Top-K/Common CC dilakukan secara terpisah pada:

```text
03_top_k.py / 04_common.py / 05_analysis.py
```

---

### `clean_features()`

Melakukan pembersihan dasar terhadap data fitur.

Yang dilakukan:

1. Mengubah `inf` dan `-inf` menjadi `NaN`.
2. Mendeteksi kolom yang seluruh nilainya `NaN`.
3. Menghapus kolom yang seluruh nilainya `NaN`.

Fungsi ini tidak menghapus Chief Complaint berdasarkan frekuensi.

---

### `build_preprocessor()`

Membangun preprocessing berdasarkan tipe fitur.

#### Fitur numerik

Pipeline:

```text
SimpleImputer(strategy="median")
        ↓
StandardScaler()
```

Artinya:

- missing value numerik diisi dengan median
- data numerik kemudian distandardisasi

#### Fitur kategorikal

Pipeline:

```text
SimpleImputer(strategy="most_frequent")
        ↓
OneHotEncoder(handle_unknown="ignore")
```

Artinya:

- missing value kategorikal diisi dengan nilai yang paling sering muncul
- kategori kemudian diubah menjadi representasi numerik menggunakan One-Hot Encoding

Preprocessing ditempatkan di dalam `Pipeline`, sehingga proses fitting preprocessing dilakukan bersama data training.

---

## 9. Skenario Class Weight

Training menggunakan lima skenario:

```text
balanced
weight_1.2
weight_1.5
weight_1.7
weight_2.0
```

### Balanced

Skenario `balanced` menggunakan pembobotan otomatis berdasarkan distribusi
kelas training.

### Weight 1.2

```text
ESI 1 = 1.2
ESI 2 = 1.0
ESI 3 = 1.0
ESI 4 = 1.0
ESI 5 = 1.2
```

### Weight 1.5

```text
ESI 1 = 1.5
ESI 2 = 1.0
ESI 3 = 1.0
ESI 4 = 1.0
ESI 5 = 1.5
```

### Weight 1.7

```text
ESI 1 = 1.7
ESI 2 = 1.0
ESI 3 = 1.0
ESI 4 = 1.0
ESI 5 = 1.7
```

### Weight 2.0

```text
ESI 1 = 2.0
ESI 2 = 1.0
ESI 3 = 1.0
ESI 4 = 1.0
ESI 5 = 2.0
```

Untuk Logistic Regression dan Random Forest, bobot diberikan melalui
parameter `class_weight`.

Untuk XGBoost, bobot kelas tidak diberikan melalui parameter
`class_weight` secara langsung. Bobot kelas dikonversi menjadi **sample
weight** menggunakan `compute_sample_weight()` dan diberikan saat proses
fitting.

Ketiga model dilatih pada kelima skenario tersebut sehingga hasil dapat
dibandingkan secara konsisten.

---

## 10. Logistic Regression

Logistic Regression dilatih pada setiap skenario class weight.

Untuk skenario manual, bobot diberikan melalui:

```text
class_weight = {
    1: weight,
    2: 1.0,
    3: 1.0,
    4: 1.0,
    5: weight
}
```

Model tetap menggunakan preprocessing yang sama dan disimpan secara
terpisah untuk setiap skenario.

---

## 11. Random Forest

Random Forest juga dilatih pada seluruh skenario class weight.

Bobot kelas manual digunakan melalui parameter `class_weight`, sedangkan
skenario `balanced` menggunakan pembobotan otomatis.

Setiap hasil training disimpan pada folder skenario masing-masing.

---

## 12. XGBoost

XGBoost digunakan sebagai model multiclass dengan:

```text
objective = "multi:softprob"
num_class = 5
```

XGBoost tidak menerima `class_weight` seperti Logistic Regression dan
Random Forest. Oleh karena itu, bobot kelas diterjemahkan menjadi bobot
per-sampel menggunakan:

```text
compute_sample_weight(
    class_weight=CLASS_WEIGHTS,
    y=y_train
)
```

Sample weight tersebut diberikan ketika pipeline XGBoost melakukan fitting.

### Label XGBoost

Karena XGBoost menggunakan label internal:

```text
0, 1, 2, 3, 4
```

sedangkan penelitian menggunakan:

```text
ESI 1, 2, 3, 4, 5
```

mapping label disimpan pada `metadata.json`:

```text
0 → ESI 1
1 → ESI 2
2 → ESI 3
3 → ESI 4
4 → ESI 5
```

Mapping ini digunakan kembali oleh tahap evaluasi.
---

## 13. Penanganan Missing Value

Preprocessing dilakukan berdasarkan tipe data.

### Numerik

```text
median imputation
```

### Kategorikal

```text
most frequent imputation
```

Selain itu, kolom yang seluruh nilainya `NaN` dihapus sebelum preprocessing.

Daftar kolom yang dihapus tersebut dicatat dalam metadata:

```json
"dropped_all_nan_columns": [...]
```

---

## 14. Penanganan Class Imbalance

Script menggunakan:

```text
class weighting
```

dan tidak menggunakan:

```text
SMOTE
oversampling
```

Untuk Logistic Regression dan Random Forest digunakan:

```text
class_weight="balanced"
```

Untuk XGBoost digunakan sample weight yang dihitung dari distribusi kelas training.

Informasi ini juga dicatat pada `metadata.json`.

---

## 15. Tidak Ada Threshold ESI 5

Script training ini tidak menerapkan threshold khusus untuk ESI 5.

Metadata mencatat:

```json
"threshold_esi5": false
```

Prediksi lima kelas ESI tetap dipertahankan:

```text
ESI 1
ESI 2
ESI 3
ESI 4
ESI 5
```

Evaluasi model dilakukan oleh:

```text
02_evaluating_models.py
```

---

## 16. Metadata

Setiap model memiliki file:

```text
metadata.json
```

Contoh struktur informasinya:

```text
created_at
script
dataset
target
feature_policy
preprocessing
class_imbalance
model
training
evaluation_policy
xgb_label_mapping
```

Metadata digunakan untuk membuat hasil training dapat ditelusuri kembali dan membantu script evaluasi mengetahui bagaimana model tersebut dibuat.

---

## 17. Alur Program

Secara umum, `main()` menjalankan proses berikut:

```text
1. Load train.csv
       ↓
2. Validasi target ESI
       ↓
3. Pilih fitur
       ↓
4. Cleaning fitur
       ↓
5. Tentukan fitur numerik & kategorikal
       ↓
6. Bangun preprocessing
       ↓
7. Train Logistic Regression
       ↓
8. Simpan model + metadata
       ↓
9. Train Random Forest
       ↓
10. Simpan model + metadata
       ↓
11. Train XGBoost
       ↓
12. Simpan model + metadata
```

---

## 18. Menjalankan Program

Pastikan struktur folder minimal:

```text
project/
├── 00_split_dataset.py
├── 01_training_models.py
├── dataset/
│   └── train.csv
└── ...
```

Jalankan:

```bash
python 01_training_models.py
```

Script menggunakan default:

```text
Training data : dataset/train.csv
Model output  : model/
Target        : esi
ESI classes   : [1, 2, 3, 4, 5]
Random state  : 42
```

---

## 19. Dependensi

Library utama yang diperlukan:

```bash
pip install pandas numpy scikit-learn joblib xgboost
```

Jika menggunakan virtual environment, instal dependensi di environment yang sama dengan environment yang digunakan untuk menjalankan seluruh pipeline.

---

## 20. Hubungan dengan Script Lain

### `00_split_dataset.py`

Menyiapkan:

```text
dataset/train.csv
dataset/test.csv
```

`01_training_models.py` hanya menggunakan:

```text
dataset/train.csv
```

---

### `02_evaluating_models.py`

Menggunakan model hasil training:

```text
model/*/model.joblib
model/*/metadata.json
```

kemudian melakukan evaluasi pada:

```text
dataset/test.csv
```

Metrik evaluasi final dihitung pada tahap ini.

---

### `03_top_k.py / 04_common.py / 05_analysis.py`

Digunakan untuk analisis eksperimen tambahan, termasuk:

```text
Top-K Chief Complaints
Common Chief Complaints
Undertriage
Overtriage
```

Script ini tidak menggantikan training baseline pada `01_training_models.py`.

---

## 21. Prinsip Pemisahan Data

Tahap training hanya menggunakan:

```text
train.csv
```

Sedangkan:

```text
test.csv
```

disimpan untuk evaluasi final.

Preprocessing juga ditempatkan di dalam pipeline sehingga preprocessing di-fit bersama data training dan kemudian dapat diterapkan secara konsisten pada data evaluasi.

Dengan demikian, `test.csv` tidak digunakan untuk proses fitting model pada script ini.

---

## 22. Ringkasan

`01_training_models.py` bertanggung jawab untuk membangun tiga model
baseline klasifikasi ESI pada lima skenario class weight menggunakan data
training:

```text
Demographic
+
Age
+
Chief Complaint
```

Lima skenario:

```text
balanced
weight_1.2
weight_1.5
weight_1.7
weight_2.0
```

Tiga model:

```text
Logistic Regression
Random Forest
XGBoost
```

Sehingga total terdapat:

```text
5 skenario × 3 model = 15 model
```

Pipeline keseluruhan:

```text
00_split_dataset.py
        ↓
dataset/train.csv + dataset/test.csv
        ↓
01_training_models.py
        ↓
model/{scenario}/{model}/
        ↓
02_evaluating_models.py
        ↓
evaluation_results/{scenario}/{model}/
        ↓
03_top_k.py
04_common.py
        ↓
05_analysis.py
```

Skenario `weight_1.2` kemudian digunakan sebagai skenario class weight yang
dipakai pada eksperimen lanjutan Top-K, Common CC, dan analisis final.
