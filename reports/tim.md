# Laporan tim — Tim 19

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`, `models/*/catatan.md`, dan pengukuran ONNX pada `reports/ukuran_latensi_onnx.md`.

## Ringkasan
Tim 19 mengembangkan model regresi untuk menghitung jumlah objek dari citra kamera pada area meja A3. Model memprediksi delapan kelas objek: `botol`, `gelas`, `kotak pensil`, `kunci`, `spidol`, `gunting`, `ponsel`, dan `buku`.

Pada Sprint 2, enam jalur model dibandingkan menggunakan data validasi `LIPATAN=0` dan tiga seed (1, 2, 3). Hasil terbaru menunjukkan CNN memperoleh `val_mae = 0.2345 ± 0.0068`, sedangkan RNN/CNN-LSTM memperoleh `0.2421 ± 0.0086`. Baseline tebak nol memperoleh MAE `0.2190`, sementara baseline tebak rata-rata latih memperoleh `0.4690`.

Jalur **RNN (`123450085`)** dipilih untuk purwarupa B-min karena memiliki ketepatan susunan lebih tinggi daripada CNN, ukuran ONNX lebih kecil, dan latensi CPU tetap rendah. Hasil validasi menunjukkan bahwa ketepatan susunan utuh masih terbatas; purwarupa digunakan sebagai estimasi awal, bukan penghitungan akurat penuh.

## Protokol
- **Pembagian data beku:** 30 susunan (`S01`–`S30`) dibagi menjadi 3 lipatan × 10 susunan dengan `seed=2026` (`src/common/split.py`). Pada `LIPATAN=0`, 20 susunan non-uji dibagi menjadi **16 susunan latih (384 citra)** dan **4 susunan validasi (96 citra)**.
- **Prapemrosesan:** Crop area meja A3 `CROP_A3 = (173, 116, 611, 355)`, resize bilinear `224 × 224`, skala `0..1`, normalisasi mean/std dihitung hanya dari data latih.
- **Metrik utama:** MAE per kelas (dan rata-rata `val_mae`), ketepatan susunan utuh (*exact match* seluruh 8 kelas setelah pembulatan), ukuran berkas ONNX (KB), dan latensi inferensi CPU per bingkai (ms).
- **Evaluasi:** Konfigurasi akhir dijalankan 3 seed (`1, 2, 3`) dan dilaporkan sebagai rerata ± simpangan baku; data uji (`--final`) tidak dipakai pada tahap validasi & purwarupa Sprint 2.

## Hasil
### Perbandingan Model (Data Validasi `LIPATAN=0`)

Angka model merupakan rata-rata ± simpangan baku antar tiga seed. Tanda `—` berarti metrik tidak tersedia pada sumber hasil yang digunakan.

| Jalur | NIM / Folder | Seed | `val_mae` | `val_rmse` | `val_r2` | Exact match | Ukuran ONNX (KB) | Latensi CPU (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CNN | `123450007` | 3 | 0.2345 ± 0.0068 | 0.4502 ± 0.0205 | -0.1878 ± 0.1084 | — | 1736.0 | 3.18 |
| Transformer | `123450064` | 3 | 0.3938 ± 0.0106 | 0.4601 ± 0.0140 | -0.2396 ± 0.0761 | — | — | — |
| Transfer Learning | `123450075` | 3 | 0.2799 ± 0.0383 | 0.4061 ± 0.0704 | 0.0158 ± 0.3271 | 0.0243 ± 0.0421 | — | — |
| **RNN (CNN-LSTM)** | `123450085` | 3 | **0.2421 ± 0.0086** | **0.4252 ± 0.0128** | **-0.0588 ± 0.0643** | **0.0833 ± 0.1443** | **916.0** | **3.62** |
| Autoencoder | `123450090` | 3 | 0.3030 ± 0.0062 | 0.4367 ± 0.0101 | — | 0.0694 ± 0.0839 | — | — |
| Non-DL (Hist + HOG + Random Forest) | `nondl` | 3 | 0.2823 ± 0.0026 | 0.4296 ± 0.0009 | -0.0798 ± 0.0046 | 0.0000 ± 0.0000 | 1191* | 92.87* |
| Baseline: tebak nol | — | — | 0.2190 | — | — | 0.0000 | — | — |
| Baseline: rata-rata latih | — | — | 0.4690 | — | — | 0.0000 | — | — |

Catatan:
- CNN dan Transformer dihitung dari tiga berkas metrik per seed.
- Transfer Learning dan Non-DL menggunakan `sprint2_summary.json`.
- RNN dan Autoencoder menggunakan ringkasan tiga seed pada `catatan.md`.
- R² Autoencoder serta exact match CNN dan Transformer tidak tersedia pada sumber ringkasan yang digunakan.
- Dua baseline dihitung langsung oleh `alat/komparasi.py`; skrip tersebut melaporkan MAE dan ketepatan susunan, bukan RMSE atau R².
- Ukuran dan latensi Non-DL bertanda `*` berasal dari pengukuran pembanding yang dicatat pada dokumentasi CNN, bukan pengukuran ulang dalam tabel tiga seed ini.
- Detail hasil tiga seed terdapat pada `reports/hasil_komparasi.md`.

## Analisis
- MAE CNN (`0.2345 ± 0.0068`) dan RNN (`0.2421 ± 0.0086`) lebih rendah daripada baseline Non-DL (`0.2823 ± 0.0026`).
- Baseline tebak nol menghasilkan MAE `0.2190`, lebih rendah daripada semua model pada validasi ini. Hal ini perlu dibaca bersama karakteristik validasi: hanya empat susunan yang terwakili dan tidak mencakup kelas `botol` maupun `gelas`.
- Nilai R² beberapa model masih negatif. Ini menunjukkan bahwa performanya belum melampaui prediksi berdasarkan rata-rata target pada evaluasi tersebut.
- Ketepatan susunan utuh masih rendah. RNN memperoleh `0.0833 ± 0.1443`, sedangkan Non-DL memperoleh `0.0000 ± 0.0000`.
- Kelas objek kecil seperti `kunci` masih menjadi tantangan. Catatan RNN melaporkan MAE kelas `kunci` sebesar `0.5173 ± 0.0248`.
- Data uji belum digunakan dalam eksperimen Sprint 2 (`n_test=0`); hasil ini adalah hasil validasi dan bukan estimasi performa pada data uji.

## Rekomendasi & Purwarupa B-min
- **Jalur terpilih untuk purwarupa:** **RNN (`models/123450085/model.onnx`)** melalui skrip `purwarupa/hitung_meja.py` (masukan `citra [1, 3, 224, 224]` skala `0..1` → keluaran `jumlah [1, 8]`).
- **Ukuran & latensi CPU:** **`916.0 KB`**, latensi median **`3.62 ms`** per bingkai (`p90 = 4.04 ms`).
- **Alasan pemilihan:** Dibanding kandidat utama lain yang sudah 3-seed dan diekspor ONNX (CNN `123450007`: `val_mae = 0.234 ± 0.007`, `1736.0 KB`, `3.18 ms`), jalur **RNN (`123450085`)** memiliki `val_mae` yang hampir setara (`0.2421 ± 0.0086`), **ketepatan susunan lebih tinggi (`0.0833 ± 0.1443` vs `0.000 ± 0.000`)**, **ukuran berkas hampir 2× lebih kecil (`916.0 KB` vs `1736.0 KB`)**, dan **latensi tetap sangat cepat (`3.62 ms` vs target 500 ms/bingkai dan non-DL 92.87 ms)**.
- **Batas berlaku:** Ketepatan susunan utuh 8 kelas masih rendah (`0.0833 ± 0.1443`), sehingga keluaran purwarupa hanya digunakan sebagai estimasi awal per kelas dan bukan penghitungan akurat penuh.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan |
|---|---|---|---|
| Devyna Sonya Palupi Sanjaya | `123450007` | CNN | Eksperimen CNN, alat ONNX dan komparasi |
| Muhammad Hanif Dzaky | `123450064` | Transformer | Eksperimen Transformer |
| Aliya Ammara Ananta | `123450075` | Transfer Learning | Eksperimen ResNet-18 |
| Juesi Apridelia Saragih | `123450085` | RNN | Reproduksi, demo dan purwarupa B-min |
| Malika Azzahra | `123450090` | Autoencoder | Penjaga Data & Protokol; eksperimen Autoencoder |

## Sumber hasil
- `reports/hasil_komparasi.md`
- `results/123450007/metrics_seed*.json`
- `results/123450064/experiments/final-seed*/metrics.json`
- `results/123450075/sprint2_summary.json`
- `models/123450085/catatan.md`
- `models/123450090/catatan.md`
- `results/nondl/sprint2_summary.json`
- `reports/ukuran_latensi_onnx.md`
