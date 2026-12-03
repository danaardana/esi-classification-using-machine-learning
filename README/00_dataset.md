# README — `00_dataset.py`

## 1. Deskripsi

`00_dataset.py` merupakan script **Exploratory Data Analysis (EDA)** untuk merangkum karakteristik dataset klasifikasi **Emergency Severity Index (ESI)** dan menyiapkan data yang ditampilkan pada dashboard.

Script ini bertanggung jawab untuk:

1. Membaca dataset original dalam format RData/RDA.
2. Menghitung jumlah data original, data dengan ESI valid 1–5, dan data discarded.
3. Merangkum distribusi kelas ESI, kelas dominan/minoritas, dan rasio ketidakseimbangan kelas.
4. Menganalisis missing values, duplikasi baris, tipe fitur, dan fitur konstan.
5. Menghitung statistik umur dan distribusi gender/sex jika kolom terkait tersedia.
6. Membaca file hasil split jika tersedia untuk membandingkan distribusi ESI pada training dan testing.
7. Menyimpan hasil analisis ke `analysis_results/dashboard_data.json` untuk dibaca oleh `index.html`.

**Penting:** script ini hanya melakukan analisis dataset. Script tidak membagi data, melakukan feature selection atau preprocessing, melatih model, maupun menjalankan analisis Chief Complaint secara khusus. Menu Chief Complaint tersedia secara terpisah pada dashboard.

---

## 2. Posisi dalam Pipeline

```text
5v_cleandf.rdata
       │
       ├─────────────────────────────┐
       ▼                             ▼
00_split_dataset.py             00_dataset.py
       │                             │
       ├── dataset/train.csv         │
       ├── dataset/test.csv          │
       └── dataset/discarded.csv     │
                    └────────┬───────┘
                             ▼
                  analysis_results/
                   dashboard_data.json
                             │
                             ▼
                         index.html
                       EDA Dashboard
```

`00_dataset.py` membaca dataset original dan, jika tersedia, file CSV hasil split. Script tidak menjalankan ulang proses split.

---

## 3. Input

### Dataset original

Default input:

```text
5v_cleandf.rdata
```

Ekstensi yang didukung adalah `.rdata` dan `.rda`. File harus berisi setidaknya satu objek yang dapat dibaca sebagai `pandas.DataFrame`, dengan kolom target `esi`.

Kelas ESI yang dianggap valid untuk analisis distribusi adalah `1`, `2`, `3`, `4`, dan `5`.

### File hasil split (opsional)

```text
dataset/
├── train.csv
├── test.csv
└── discarded.csv
```

File tersebut merupakan keluaran script split dataset. Jika file training/testing tidak tersedia, analisis dataset original tetap dapat dijalankan, tetapi perbandingan distribusi training/testing tidak berdasarkan data split aktual.

---

## 4. Output

Output default:

```text
analysis_results/
└── dashboard_data.json
```

Folder output dibuat otomatis jika belum ada.

`dashboard_data.json` menyimpan ringkasan untuk dashboard, termasuk:

- jumlah data original, ESI valid, dan discarded;
- jumlah fitur serta baris duplikat;
- distribusi jumlah dan persentase kelas ESI 1–5;
- kelas dominan, kelas minoritas, dan rasio mayoritas/minoritas;
- missing values secara keseluruhan dan per fitur;
- statistik umur dan distribusi gender/sex jika kolom ditemukan;
- jumlah fitur numerik, fitur kategorikal/tipe lain, dan fitur konstan;
- tipe data tiap fitur;
- lokasi file sumber yang digunakan.

Struktur dan nama field JSON menjadi kontrak antara script Python dan `index.html`. Jika field JSON diubah, kode frontend yang membacanya mungkin perlu disesuaikan.

---

## 5. Target ESI dan Distribusi Kelas

Target analisis adalah kolom `esi`, dengan lima kelas:

```text
ESI 1
ESI 2
ESI 3
ESI 4
ESI 5
```

Nilai target dikonversi menjadi numerik untuk keperluan analisis. Nilai yang tidak dapat dikonversi atau berada di luar rentang 1–5 tidak dimasukkan ke distribusi ESI valid.

Untuk setiap kelas, script menghitung:

- `count`: jumlah data dalam kelas;
- `percentage`: persentase kelas terhadap seluruh data dengan ESI valid.

Semua kelas 1–5 tetap dicantumkan dalam hasil, termasuk kelas dengan jumlah nol, agar urutan kategori grafik konsisten.

### Ketidakseimbangan kelas

- **Kelas dominan:** kelas dengan jumlah data terbanyak.
- **Kelas minoritas:** kelas dengan jumlah data paling sedikit.
- **Rasio mayoritas/minoritas:** jumlah kelas terbanyak dibagi jumlah kelas paling sedikit yang memiliki data.

Rasio tersebut merupakan ringkasan deskriptif. Script tidak melakukan SMOTE, oversampling, undersampling, atau penyeimbangan kelas lainnya.

---

## 6. Analisis Kualitas Dataset

### Missing values

Script menghitung jumlah nilai ESI yang tidak dapat dikonversi menjadi numerik, missing value pada kolom umur jika tersedia, total sel kosong dan persentasenya, jumlah fitur dengan missing value, serta hingga 20 fitur dengan missing value terbanyak.

Script hanya melaporkan missing value; tidak melakukan *imputation*.

### Duplikasi baris

Jumlah baris duplikat dihitung menggunakan `DataFrame.duplicated()`. Baris duplikat tidak dihapus.

### Fitur konstan

Fitur konstan adalah fitur dengan satu nilai unik; nilai kosong ikut diperhitungkan dalam pemeriksaan keunikan. Script menghitung jumlahnya dan menyimpan hingga 30 nama fitur konstan. Fitur tersebut tidak dihapus.

### Tipe fitur

Script menghitung jumlah fitur numerik dan kategorikal/tipe lain serta mencatat tipe data setiap fitur. Tipe data tidak diubah oleh script ini.

---

## 7. Statistik Demografi

Analisis demografi dilakukan jika kolom yang sesuai ditemukan.

### Umur

Script mencari kolom `age` atau `in_years`. Jika tersedia dan memiliki nilai numerik, script menghitung jumlah nilai yang dapat digunakan, missing value, mean, median, standar deviasi, nilai minimum/maksimum, Q1, Q3, dan histogram dengan 10 bin.

### Gender/sex

Script mencari kolom `gender` atau `sex`. Jika ditemukan, script menghitung jumlah dan persentase setiap kategori. Nilai kosong ditampilkan sebagai kategori `Missing` pada ringkasan. Dataset sumber tidak diubah.

---

## 8. Perbandingan Dataset, Training, dan Testing

Jika file `train.csv` dan `test.csv` tersedia, script menghitung distribusi ESI untuk:

- dataset original dengan ESI valid;
- training set;
- testing set.

Perbandingan grafik menunjukkan distribusi kelas pada kelompok data yang berbeda, **bukan tren berdasarkan waktu**. Script EDA tidak melakukan split ulang. Informasi konfigurasi split yang dicatat pada JSON mengikuti konfigurasi pipeline, yaitu 80:20, stratified, dan random state 42.

---

## 9. Hal yang Tidak Dilakukan

Script ini tidak melakukan:

```text
train-test split
feature selection
missing value imputation
standardization atau scaling
one-hot encoding
SMOTE / oversampling / undersampling
model training
model evaluation
analisis Top-K atau Common Chief Complaint
```

Jumlah kolom dengan awalan `cc_` hanya disimpan sebagai metadata jumlah fitur, bukan sebagai analisis frekuensi Chief Complaint. Analisis Chief Complaint dilakukan melalui menu atau script tersendiri.

---

## 10. Library yang Digunakan

- `argparse`: membaca parameter command line.
- `pathlib`: mengelola lokasi file dan folder.
- `json`: menyimpan ringkasan dalam format JSON.
- `pandas`: membaca CSV dan melakukan analisis data.
- `pyreadr`: membaca file `.rdata` atau `.rda`.
- `numpy`: membantu membuat histogram umur ketika analisis umur dapat dilakukan.

---

## 11. Fungsi-Fungsi Utama

### `load_rdata()`
Membaca file RData/RDA dan mencari objek berbentuk `DataFrame`. Menghasilkan error jika file tidak ditemukan atau tidak memiliki DataFrame yang dapat digunakan.

### `load_csv()`
Membaca file CSV hasil split. File split bersifat opsional sehingga fungsi dapat mengembalikan `None` ketika file tidak tersedia.

### `normalized_esi()`
Memastikan kolom `esi` tersedia dan mengonversi nilai target menjadi numerik. Nilai yang tidak dapat dikonversi menjadi `NaN`.

### `valid_esi_df()`
Mengambil baris dengan ESI valid 1–5 untuk keperluan analisis distribusi.

### `esi_distribution()`
Menghitung jumlah dan persentase setiap kelas ESI 1–5, termasuk kelas dengan jumlah nol.

### `choose_column()`
Memilih kolom yang tersedia dari nama alternatif, tanpa membedakan huruf besar dan kecil. Digunakan untuk mencari kolom umur dan gender/sex.

### `build_summary()`
Menggabungkan hasil EDA menjadi satu struktur data yang akan ditulis ke JSON.

### `main()`
Mengatur pembacaan parameter, memuat dataset, menjalankan analisis, menyimpan JSON, dan menampilkan ringkasan hasil ke terminal.

---

## 12. Command Line Arguments

Script menyediakan lima parameter.

| Parameter | Default | Keterangan |
|---|---|---|
| `--data-path` | `5v_cleandf.rdata` | Lokasi dataset original |
| `--train-path` | `dataset/train.csv` | Lokasi CSV training |
| `--test-path` | `dataset/test.csv` | Lokasi CSV testing |
| `--discarded-path` | `dataset/discarded.csv` | Lokasi CSV discarded |
| `--output-dir` | `analysis_results` | Folder output JSON |

Contoh penggunaan:

```bash
python 00_dataset.py \
    --data-path 5v_cleandf.rdata \
    --train-path dataset/train.csv \
    --test-path dataset/test.csv \
    --discarded-path dataset/discarded.csv \
    --output-dir analysis_results
```

Jika `discarded.csv` tidak ditemukan, script memperkirakan jumlah discarded dari selisih jumlah baris original dan baris dengan ESI valid. File train/test juga opsional untuk analisis dasar, tetapi diperlukan untuk perbandingan distribusi split yang aktual.

---

## 13. Cara Menjalankan

Struktur proyek yang disarankan:

```text
project/
├── 00_dataset.py
├── 5v_cleandf.rdata
├── index.html
└── dataset/
    ├── train.csv
    ├── test.csv
    └── discarded.csv
```

Jalankan dari direktori proyek:

```bash
python 00_dataset.py
```

Jika berhasil, script membuat atau memperbarui:

```text
analysis_results/dashboard_data.json
```

Pastikan `index.html` membaca file JSON dari lokasi yang sesuai dengan konfigurasi dashboard.

---

## 14. Contoh Output Terminal

```text
============================================================
ESI DATASET EDA — ANALISIS SAJA, TANPA SPLIT
============================================================
[INFO] R object digunakan: <nama_objek>
Total data original : ...
Data valid ESI 1–5  : ...
Data discarded      : ...
Total fitur         : ...
Duplikasi baris     : ...
Kelas dominan       : ESI ...
Kelas minoritas     : ESI ...
Output              : .../analysis_results/dashboard_data.json
```

Nilai aktual bergantung pada dataset yang digunakan.

---

## 15. Hubungan dengan `index.html`

`00_dataset.py` bertindak sebagai bagian backend analisis, sedangkan `index.html` bertindak sebagai frontend dashboard.

```text
Dataset RData + CSV hasil split
              │
              ▼
        00_dataset.py
              │
              ▼
analysis_results/dashboard_data.json
              │
              ▼
          index.html
              │
              ▼
        EDA Dashboard
```

Script Python menyiapkan nilai dan ringkasan. `index.html` menggunakan JSON tersebut untuk menampilkan kartu statistik dan grafik. Jika struktur JSON berubah, bagian frontend yang membaca field terkait perlu diperiksa.

---

## 16. Batasan Interpretasi

1. EDA bersifat deskriptif dan tidak membuktikan hubungan sebab-akibat.
2. Validasi ESI hanya memeriksa nilai target, bukan kebenaran klinis label.
3. Missing value hanya dihitung, tidak diimputasi.
4. Duplikasi dan fitur konstan hanya dilaporkan, tidak dihapus.
5. Statistik umur dan gender/sex hanya tersedia jika kolom yang sesuai ditemukan.
6. Hasil training/testing bergantung pada file split yang tersedia; script tidak membuat split pengganti.
7. Analisis isi atau frekuensi Chief Complaint tidak dilakukan di script ini.

---

## 17. Ringkasan

`00_dataset.py` merangkum distribusi target ESI dan kualitas dataset untuk dashboard. Script membaca dataset original, menganalisis distribusi kelas, missing values, duplikasi, tipe dan fitur konstan, serta statistik demografi jika tersedia. Jika file split tersedia, script juga merangkum distribusi ESI pada training dan testing.

Seluruh hasil disimpan ke `analysis_results/dashboard_data.json` untuk digunakan oleh `index.html`. Proses EDA ini tetap terpisah dari split dataset, preprocessing, training, dan evaluasi model.
