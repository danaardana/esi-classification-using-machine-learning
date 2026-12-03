# README --- 04 Common Chief Complaint

## 1. Tujuan

Script `04_common.py` digunakan untuk melakukan eksperimen **Common
Chief Complaint (CC)** pada klasifikasi 5 tingkat Emergency Severity
Index (ESI).

Berbeda dengan Top-K, fitur CC pada skenario Common CC dipilih
berdasarkan **occurrence/frekuensi masing-masing Chief Complaint pada
data training**, kemudian hanya CC yang memenuhi threshold rata-rata
occurrence yang digunakan sebagai fitur model.

Eksperimen menggunakan tiga model:

1.  Logistic Regression
2.  Random Forest
3.  XGBoost

Class weight yang digunakan adalah **Weight 1.2**, yaitu skenario yang
telah dipilih dari analisis class-weight sebelumnya.

------------------------------------------------------------------------

## 2. Konfigurasi Class Weight

Konfigurasi yang digunakan:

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

ESI 1 dan ESI 5 memperoleh bobot 1.2, sedangkan ESI 2, 3, dan 4
menggunakan bobot 1.0.

Weight 1.2 digunakan secara konsisten untuk ketiga model.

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

-   menentukan fitur Common CC;
-   menghitung occurrence setiap CC;
-   menentukan threshold;
-   melakukan preprocessing;
-   melatih model.

### Test data

`test.csv` hanya digunakan setelah model selesai dilatih untuk:

-   menghasilkan prediksi;
-   menghitung metrik evaluasi;
-   menghitung undertriage dan overtriage.

Pemilihan fitur Common CC dilakukan menggunakan training data sehingga
test set tidak digunakan dalam proses feature selection.

------------------------------------------------------------------------

## 4. Identifikasi Chief Complaint

Fitur Chief Complaint dikenali dari kolom dengan prefix:

``` text
cc_
```

Fitur `cc_other` tidak digunakan sebagai fitur Common CC yang dipilih.

Selain fitur CC, model dapat menggunakan fitur dasar:

-   umur (`age` atau `in_years`);
-   gender/sex jika tersedia.

------------------------------------------------------------------------

## 5. Perhitungan Occurrence Common CC

Untuk setiap fitur `cc_*`, script menghitung frekuensi kemunculannya
pada data training.

Secara konseptual:

``` text
occurrence(CC) =
jumlah record training yang memiliki CC tersebut
```

Kemudian occurrence dikonversi menjadi persentase terhadap jumlah data
training:

\[ P(c_i)=`\frac{f(c_i)}{N}`{=tex}`\times100`{=tex} \]

dengan:

-   (f(c_i)) = frekuensi Chief Complaint ke-(i);
-   \(N\) = jumlah record training;
-   (P(c_i)) = persentase occurrence Chief Complaint ke-(i).

------------------------------------------------------------------------

## 6. Penentuan Threshold

Threshold Common CC ditentukan dari rata-rata persentase occurrence
seluruh fitur CC yang dihitung:

\[ T=`\operatorname{mean}`{=tex}(P(c_i)) \]

Sebuah Chief Complaint dipilih sebagai Common CC apabila:

\[ P(c_i)`\geq `{=tex}T \]

Dengan demikian, Common CC bukan ditentukan berdasarkan jumlah K
tertentu seperti Top-K, tetapi berdasarkan apakah occurrence CC tersebut
memenuhi threshold rata-rata.

------------------------------------------------------------------------

## 7. Fitur yang Digunakan Model

Setelah Common CC ditentukan, fitur model terdiri dari:

``` text
age/in_years
+
gender/sex (jika tersedia)
+
Common CC
```

CC yang tidak memenuhi threshold tidak digunakan dalam feature
representation Common CC.

Hasil feature selection disimpan sehingga daftar Common CC yang
digunakan dapat diperiksa kembali.

------------------------------------------------------------------------

## 8. Preprocessing

Preprocessing dilakukan menggunakan `Pipeline` dan `ColumnTransformer`.

### Fitur numerik

Untuk umur dan fitur numerik `cc_*`:

1.  Missing value diisi menggunakan median.
2.  Data distandardisasi dengan `StandardScaler`.

### Fitur kategorikal

Untuk fitur kategorikal:

1.  Missing value diisi menggunakan nilai yang paling sering muncul.
2.  Kategori diubah menjadi representasi numerik menggunakan
    `OneHotEncoder`.
3.  Kategori yang hanya muncul pada test set ditangani dengan:

``` python
handle_unknown="ignore"
```

Preprocessing dibangun sebagai bagian dari pipeline model agar
transformasi training dan test menggunakan aturan yang sama.

------------------------------------------------------------------------

## 9. Model dan Penerapan Class Weight

### Logistic Regression

Class weight diberikan langsung melalui parameter:

``` python
class_weight=CLASS_WEIGHTS
```

### Random Forest

Class weight juga diberikan langsung melalui:

``` python
class_weight=CLASS_WEIGHTS
```

### XGBoost

XGBoost tidak menerima `class_weight` secara langsung seperti Logistic
Regression dan Random Forest.

Karena itu, `CLASS_WEIGHTS` dikonversi menjadi bobot setiap sampel
training menggunakan:

``` python
compute_sample_weight(
    class_weight=CLASS_WEIGHTS,
    y=y_train_labels,
)
```

Bobot tersebut kemudian diberikan ketika pipeline melakukan training:

``` python
model__sample_weight=sample_weights
```

Dengan demikian, ketiga model tetap menggunakan **skenario Weight 1.2**.

------------------------------------------------------------------------

## 10. Konsistensi dengan Model Weight 1.2

Model dasar diambil dari:

``` text
model/weight_1.2/<model_name>/
```

Estimator kemudian di-`clone()` untuk eksperimen Common CC.

Tujuannya adalah menggunakan konfigurasi model yang sama dengan model
Weight 1.2 sebelumnya, sementara representasi fitur diganti menjadi
Common CC.

Struktur model sumber:

``` text
model/
└── weight_1.2/
    ├── logistic_regression/
    ├── random_forest/
    └── xgboost/
```

------------------------------------------------------------------------

## 11. Evaluasi

Setelah training, model diuji menggunakan `dataset/test.csv`.

Metrik yang dihitung meliputi:

-   Accuracy
-   Balanced Accuracy
-   Precision Macro
-   Recall Macro
-   F1-Score Macro
-   AUROC OvR Macro
-   Confusion Matrix
-   Classification Report

Script juga menghitung kesalahan triase:

-   Undertriage
-   Overtriage
-   Correct predictions
-   Error count
-   Error rate

### Klasifikasi kesalahan triase

Undertriage:

``` text
predicted ESI > actual ESI
```

Overtriage:

``` text
predicted ESI < actual ESI
```

Perhitungan dilakukan berdasarkan label ESI 1--5.

------------------------------------------------------------------------

## 12. Penanganan Label XGBoost

Untuk training XGBoost, label ESI dipetakan dari:

``` text
ESI 1 → 0
ESI 2 → 1
ESI 3 → 2
ESI 4 → 3
ESI 5 → 4
```

Setelah prediksi, label dikembalikan ke skala ESI 1--5.

Probability XGBoost juga dikembalikan ke urutan kelas ESI 1--5 sebelum
digunakan untuk perhitungan AUROC.

------------------------------------------------------------------------

## 13. Output

Hasil feature selection Common CC disimpan pada:

``` text
analysis_results/
└── common_cc/
    └── feature_selection.json
```

Hasil evaluasi setiap model:

``` text
analysis_results/
└── common_cc/
    ├── logistic_regression/
    │   └── metrics.json
    ├── random_forest/
    │   └── metrics.json
    └── xgboost/
        └── metrics.json
```

Model hasil eksperimen:

``` text
model/
└── common_cc/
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

## 14. Cara Menjalankan

Dengan konfigurasi default:

``` bash
python 04_common.py
```

Script akan menggunakan:

``` text
Train        : dataset/train.csv
Test         : dataset/test.csv
Class weight : Weight 1.2
Model        : LR, RF, XGBoost
Output       : analysis_results/ dan model/
```

Jika tersedia argumen command-line pada script, konfigurasi dataset,
model directory, dan output directory dapat disesuaikan sesuai parameter
yang tersedia.

------------------------------------------------------------------------

## 15. Alur Proses

Secara keseluruhan:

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
Hitung occurrence CC pada training
        │
        ▼
Hitung persentase occurrence
        │
        ▼
Hitung threshold rata-rata
        │
        ▼
Pilih Common CC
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

## 16. Ringkasan Eksperimen

Eksperimen `04_common.py` menggunakan:

``` text
Feature representation : Common CC
Class weight            : Weight 1.2
Model                   : Logistic Regression
                          Random Forest
                          XGBoost
```

Common CC ditentukan berdasarkan persentase occurrence yang memenuhi
threshold rata-rata occurrence pada training data.

Hasil dari `04_common.py` kemudian digunakan bersama hasil:

-   `01_training_models.py` / `02_evaluating_models.py` untuk All CC;
-   `03_top_k.py` untuk Top-K CC;

dalam `05_analysis.py` untuk perbandingan akhir.
