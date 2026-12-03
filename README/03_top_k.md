# README --- 03 Top-K Chief Complaint

## 1. Tujuan

Script `03_top_k.py` digunakan untuk melakukan eksperimen **feature
representation Top-K Chief Complaint (CC)** pada klasifikasi 5 tingkat
Emergency Severity Index (ESI).

Eksperimen ini membatasi fitur Chief Complaint menjadi **K CC dengan
frekuensi tertinggi** berdasarkan data training, kemudian melatih dan
mengevaluasi tiga model:

1.  Logistic Regression
2.  Random Forest
3.  XGBoost

Untuk eksperimen ini digunakan **class weight Weight 1.2** yang telah
dipilih dari analisis skenario class weight pada script
`01_training_models.py` dan `02_evaluating_models.py`.

------------------------------------------------------------------------

## 2. Konfigurasi Utama

Konfigurasi class weight yang digunakan:

``` python
CLASS_WEIGHT_SCENARIO = "weight_1.2"

CLASS_WEIGHTS = {
    1: 1.2,
    2: 1.0,
    3: 1.0,
    4: 1.0,
    5: 1.2,
}
```

Artinya, ESI 1 dan ESI 5 diberi bobot lebih tinggi dibandingkan ESI 2,
3, dan 4.

Nilai Top-K default:

``` python
DEFAULT_TOP_K = 20
```

Sehingga secara default eksperimen memilih **20 Chief Complaint dengan
frekuensi tertinggi**.

------------------------------------------------------------------------

## 3. Data Input

Script menggunakan:

``` text
dataset/
├── train.csv
└── test.csv
```

### Training data

`train.csv` digunakan untuk:

-   menentukan fitur Top-K;
-   melakukan preprocessing;
-   melatih model.

### Test data

`test.csv` hanya digunakan untuk:

-   menghasilkan prediksi;
-   menghitung metrik evaluasi;
-   menghitung undertriage dan overtriage.

Pemilihan Top-K dilakukan hanya berdasarkan training data sehingga
informasi dari test set tidak digunakan saat feature selection.

------------------------------------------------------------------------

## 4. Penentuan Fitur Top-K

Fitur Chief Complaint dikenali berdasarkan nama kolom dengan prefix:

``` text
cc_
```

`cc_other` tidak digunakan dalam pemilihan Top-K.

Untuk setiap fitur CC, script menghitung jumlah record training yang
memiliki CC tersebut:

``` text
frequency(CC) = jumlah record dengan nilai CC > 0
```

Seluruh CC kemudian diurutkan berdasarkan frekuensi terbesar.

Jika terdapat frekuensi yang sama, nama fitur digunakan sebagai
tie-breaker agar hasil pengurutan tetap konsisten.

Kemudian dipilih:

``` text
Top-K = K CC dengan frekuensi tertinggi
```

Secara default:

``` text
K = 20
```

Fitur dasar yang ikut digunakan adalah:

-   umur (`age` atau `in_years`);
-   gender/sex jika tersedia;
-   Top-K Chief Complaint.

------------------------------------------------------------------------

## 5. Preprocessing

Preprocessing dibuat dalam `Pipeline` dan `ColumnTransformer`.

### Fitur numerik

Untuk fitur numerik, termasuk umur dan fitur `cc_*`:

1.  Missing value diisi menggunakan median.
2.  Data distandardisasi menggunakan `StandardScaler`.

### Fitur kategorikal

Untuk fitur kategorikal:

1.  Missing value diisi menggunakan nilai yang paling sering muncul.
2.  Kategori diubah menjadi fitur numerik menggunakan `OneHotEncoder`.
3.  Kategori baru pada test set ditangani menggunakan:

``` python
handle_unknown="ignore"
```

Pipeline yang sama digunakan pada training dan test sehingga
preprocessing tidak dilakukan secara terpisah dengan aturan yang
berbeda.

------------------------------------------------------------------------

## 6. Model dan Class Weight

Ketiga model menggunakan konfigurasi class weight **Weight 1.2**.

### Logistic Regression

Weight diberikan melalui parameter:

``` python
class_weight=CLASS_WEIGHTS
```

### Random Forest

Weight juga diberikan melalui:

``` python
class_weight=CLASS_WEIGHTS
```

### XGBoost

XGBoost tidak menggunakan parameter `class_weight` secara langsung.

Class weight dikonversi menjadi bobot untuk setiap baris training
menggunakan:

``` python
compute_sample_weight(
    class_weight=CLASS_WEIGHTS,
    y=y_train_labels,
)
```

Kemudian bobot tersebut diberikan saat proses `fit()` sebagai:

``` python
model__sample_weight=sample_weights
```

Dengan demikian, ketiga model tetap menggunakan skenario Weight 1.2,
tetapi mekanisme penerapannya berbeda sesuai dengan implementasi
masing-masing model.

------------------------------------------------------------------------

## 7. Konsistensi dengan Model Sebelumnya

Script mengambil estimator dari model pada:

``` text
model/weight_1.2/<model_name>/
```

Estimator tersebut kemudian di-`clone()` untuk membuat model baru pada
eksperimen Top-K.

Tujuannya adalah mempertahankan konfigurasi/hyperparameter model
baseline yang telah digunakan sebelumnya, sementara feature
representation diganti menjadi Top-K CC.

Struktur sumber model:

``` text
model/
└── weight_1.2/
    ├── logistic_regression/
    ├── random_forest/
    └── xgboost/
```

------------------------------------------------------------------------

## 8. Evaluasi

Setelah training, model dievaluasi menggunakan `dataset/test.csv`.

Metrik yang dihitung:

-   Accuracy
-   Balanced Accuracy
-   Precision Macro
-   Recall Macro
-   F1-Score Macro
-   AUROC OvR Macro
-   Confusion Matrix
-   Classification Report

Selain metrik klasifikasi, script juga menghitung:

-   Undertriage
-   Overtriage
-   Correct predictions
-   Error count
-   Error rate

### Definisi error triase pada script

Undertriage:

``` text
predicted ESI > actual ESI
```

Overtriage:

``` text
predicted ESI < actual ESI
```

Hasil undertriage dan overtriage juga dihitung berdasarkan ESI aktual
1--5.

------------------------------------------------------------------------

## 9. Penanganan Label XGBoost

XGBoost menggunakan label internal:

``` text
ESI 1 → 0
ESI 2 → 1
ESI 3 → 2
ESI 4 → 3
ESI 5 → 4
```

Sebelum evaluasi, hasil prediksi dikembalikan ke label ESI asli 1--5.

Probability XGBoost juga disusun kembali ke urutan:

``` text
ESI 1, ESI 2, ESI 3, ESI 4, ESI 5
```

Hal ini dilakukan agar confusion matrix, classification report, dan
AUROC menggunakan representasi kelas ESI yang konsisten.

------------------------------------------------------------------------

## 10. Output

Hasil feature selection disimpan pada:

``` text
analysis_results/
└── top_k/
    └── feature_selection.json
```

Hasil evaluasi setiap model disimpan pada:

``` text
analysis_results/
└── top_k/
    ├── logistic_regression/
    │   └── metrics.json
    ├── random_forest/
    │   └── metrics.json
    └── xgboost/
        └── metrics.json
```

Model hasil eksperimen disimpan pada:

``` text
model/
└── top_k/
    ├── logistic_regression/
    │   ├── model.joblib
    │   └── metadata.json
    ├── random_forest/
    │   ├── model.joblib
    │   └── metadata.json
    └── xgboost/
        ├── model.joblib
        └── metadata.json
```

------------------------------------------------------------------------

## 11. Cara Menjalankan

Dengan konfigurasi default:

``` bash
python 03_top_k.py
```

Perintah tersebut menggunakan:

``` text
Train : dataset/train.csv
Test  : dataset/test.csv
Model : model/
Output: analysis_results/
Top-K : 20
```

Untuk mengubah jumlah Top-K:

``` bash
python 03_top_k.py --top-k 10
```

Contoh menggunakan dataset atau folder model yang berbeda:

``` bash
python 03_top_k.py \
    --train-path dataset/train.csv \
    --test-path dataset/test.csv \
    --model-dir model \
    --output-dir analysis_results \
    --top-k 20
```

------------------------------------------------------------------------

## 12. Alur Proses

Secara keseluruhan, proses `03_top_k.py` adalah:

``` text
train.csv + test.csv
        │
        ▼
Load dataset
        │
        ▼
Validasi target ESI 1–5
        │
        ▼
Identifikasi age + sex + cc_*
        │
        ▼
Hitung frekuensi CC dari training data
        │
        ▼
Pilih Top-K CC
        │
        ▼
Basic cleaning
        │
        ▼
Bangun preprocessing Pipeline
        │
        ├───────────────┬───────────────┐
        ▼               ▼               ▼
       LR              RF             XGBoost
        │               │               │
        └───────────────┴───────────────┘
                        │
                 Weight 1.2
                        │
                        ▼
                 Evaluasi test set
                        │
                        ▼
       ┌─────────────────────────────────┐
       │ Accuracy / Balanced Accuracy    │
       │ Precision / Recall / F1         │
       │ AUROC / Confusion Matrix        │
       │ Undertriage / Overtriage        │
       └─────────────────────────────────┘
                        │
                        ▼
              Simpan model & hasil
```

------------------------------------------------------------------------

## 13. Ringkasan Eksperimen

Eksperimen `03_top_k.py` memiliki satu konfigurasi feature
representation:

``` text
Top-K CC
```

dengan:

``` text
Top-K default = 20
Class weight  = Weight 1.2
Model         = LR, RF, XGBoost
```

Sehingga terdapat **3 model** yang dilatih dan dievaluasi pada skenario
Top-K.

Hasil dari script ini kemudian dapat digunakan oleh script
`05_analysis.py` untuk dibandingkan dengan:

-   All CC;
-   Common CC.
