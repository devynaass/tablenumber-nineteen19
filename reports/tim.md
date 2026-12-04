# Laporan tim — Tim 19

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`, `models/*/catatan.md`, dan pengukuran ONNX pada `reports/ukuran_latensi_onnx.md`.

## Ringkasan
Tim 19 membandingkan jalur model deep learning (CNN dari nol, Transfer Learning, RNN/CNN-LSTM, Transformer, Autoencoder) dan baseline non-DL pada kasus **regresi penghitungan jumlah objek 8 kelas di atas meja A3** (`botol`, `gelas`, `kotak pensil`, `kunci`, `spidol`, `gunting`, `ponsel`, `buku`). Pada Sprint 2 (`LIPATAN=0`), penyempurnaan CNN (`val_mae = 0.234 ± 0.007`) dan RNN (`val_mae = 0.2421 ± 0.0086`) melampaui baseline non-DL tim (`0.2944`), dengan jalur **RNN (`123450085`)** dipilih untuk purwarupa B-min karena ukuran ONNX paling ringkas (`916.0 KB`), latensi CPU cepat (`3.62 ms`), dan ketepatan susunan lebih baik (`0.0833 ± 0.1443`).

## Protokol
- **Pembagian data beku:** 30 susunan (`S01`–`S30`) dibagi menjadi 3 lipatan × 10 susunan dengan `seed=2026` (`src/common/split.py`). Pada `LIPATAN=0`, 20 susunan non-uji dibagi menjadi **16 susunan latih (384 citra)** dan **4 susunan validasi (96 citra)**.
- **Prapemrosesan:** Crop area meja A3 `CROP_A3 = (173, 116, 611, 355)`, resize bilinear `224 × 224`, skala `0..1`, normalisasi mean/std dihitung hanya dari data latih.
- **Metrik utama:** MAE per kelas (dan rata-rata `val_mae`), ketepatan susunan utuh (*exact match* seluruh 8 kelas setelah pembulatan), ukuran berkas ONNX (KB), dan latensi inferensi CPU per bingkai (ms).
- **Evaluasi:** Konfigurasi akhir dijalankan 3 seed (`1, 2, 3`) dan dilaporkan sebagai rerata ± simpangan baku; data uji (`--final`) tidak dipakai pada tahap validasi & purwarupa Sprint 2.

## Hasil
### Perbandingan Model (Data Validasi `LIPATAN=0`)

| Jalur | NIM / Folder | Seed | `val_mae` | `val_rmse` | Ketepatan susunan | Ukuran ONNX (KB) | Latensi CPU (ms) | Status Sprint 2 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Patokan: tebak nol | — | — | 0.219 | — | 0.000 | — | — | Patokan |
| Baseline non-DL | `baseline` | 1 | 0.2944 | 0.4101 | — | — | — | Sprint 1 |
| CNN (dari nol) | `123450007` | 3 | 0.234 ± 0.007 | 0.431* | 0.000 ± 0.000 | 1736.0 | 3.18 (p90 3.86) | 3 seed + ONNX |
| **RNN (CNN-LSTM)** | `123450085` | 3 | **0.2421 ± 0.0086** | **0.4252 ± 0.0128** | **0.0833 ± 0.1443** | **916.0** | **3.62 (p90 4.04)** | 3 seed + ONNX |
| Transfer Learning (ResNet-18) | `123450075` | 1 | 0.3018 | 0.4019 | — | — | — | 1 seed |
| Transformer | `123450064` | 1 | 0.4120 | 0.4773 | — | — | — | 1 seed |
| Autoencoder | `123450090` | 1 | 0.7473 | 0.9116 | — | — | — | 1 seed |

\*`val_rmse` CNN dari `results/123450007/metrics.json`; pengukuran ukuran & latensi ONNX dilakukan pada CPU yang sama (`LAPTOP-0GEJNLUC | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD | 16 core`, batch 1, median 100 kali). Catatan Sprint 2 CNN juga mencatat model non-DL `rf_seed1.joblib` berukuran `1191 KB` dengan latensi `92.87 ms`.

**Analisis kesalahan utama:** Validasi `LIPATAN=0` hanya memuat 4 susunan (`1–3` objek, tanpa `botol` maupun `gelas`), sehingga tebakan nol sudah menghasilkan `val_mae = 0.219`. Pada CNN maupun RNN, kelas berukuran kecil seperti `kunci` memiliki MAE paling tinggi (`0.590` pada CNN; `0.5173 ± 0.0248` pada RNN) dan sering terlewat saat di-resize ke `224 × 224`.

## Analisis
- **Perbaikan di Sprint 2:** Penggantian loss `MSE` ke `L1Loss`, penggunaan `AdamW` + `CosineAnnealingLR`, normalisasi statistik latih, serta augmentasi pencahayaan/geser memangkas `val_mae` RNN secara drastis dari `0.5132` (Sprint 1) menjadi `0.2421 ± 0.0086`, dan menjaga konsistensi CNN di `0.234 ± 0.007`.
- **Fakta eksperimen vs batas data:** Meskipun `val_mae` sudah mengungguli baseline non-DL (`0.2944`), `val_r2` masih mendekati nol atau sedikit negatif dan ketepatan susunan utuh tetap rendah (`0.000` pada CNN, `0.0833 ± 0.1443` pada RNN). Hal ini terutama disebabkan jumlah susunan latih yang terbatas (16 susunan) dan kecilnya piksel objek seperti `kunci` dan `spidol`.

## Rekomendasi & Purwarupa B-min
- **Jalur terpilih untuk purwarupa:** **RNN (`models/123450085/model.onnx`)** melalui skrip `purwarupa/hitung_meja.py` (masukan `citra [1, 3, 224, 224]` skala `0..1` → keluaran `jumlah [1, 8]`).
- **Ukuran & latensi CPU:** **`916.0 KB`**, latensi median **`3.62 ms`** per bingkai (`p90 = 4.04 ms`).
- **Alasan pemilihan:** Dibanding kandidat utama lain yang sudah 3-seed dan diekspor ONNX (CNN `123450007`: `val_mae = 0.234 ± 0.007`, `1736.0 KB`, `3.18 ms`), jalur **RNN (`123450085`)** memiliki `val_mae` yang hampir setara (`0.2421 ± 0.0086`), **ketepatan susunan lebih tinggi (`0.0833 ± 0.1443` vs `0.000 ± 0.000`)**, **ukuran berkas hampir 2× lebih kecil (`916.0 KB` vs `1736.0 KB`)**, dan **latensi tetap sangat cepat (`3.62 ms` vs target 500 ms/bingkai dan non-DL 92.87 ms)**.
- **Batas berlaku:** Ketepatan susunan utuh 8 kelas masih rendah (`0.0833 ± 0.1443`), sehingga keluaran purwarupa hanya digunakan sebagai estimasi awal per kelas dan bukan penghitungan akurat penuh.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|
| — | `123450007` | CNN | — | Eksperimen CNN, alat ONNX & komparasi |
| Juesi Apridelia Saragih | `123450085` | RNN | Reproduksi, Demo & Purwarupa B-min | Eksperimen RNN, ekspor ONNX RNN, pengukuran & dokumentasi Purwarupa B-min |
| — | `123450075` | Transfer Learning | — | Eksperimen ResNet-18 |
| — | `123450064` | Transformer | — | Eksperimen Transformer |
| — | `123450090` | Autoencoder | Penjaga Data & Protokol | Pembekuan protokol & Autoencoder |

Komponen yang belum lengkap 3-seed pada `main` saat dokumen ini diperbarui: jalur Transfer Learning (`123450075`), Transformer (`123450064`), dan Autoencoder (`123450090`) baru mencatatkan hasil 1 seed di `results/*/metrics.json`.
