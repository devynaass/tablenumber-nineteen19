# Tim 19 — Deteksi dan Penghitungan Objek pada Meja

**Capstone Deep Learning — Program Studi Sains Data, ITERA**

Repositori ini berisi proyek Tim 19 untuk mendeteksi dan menghitung jumlah objek pada area meja A3 menggunakan citra kamera. Proyek membandingkan enam pendekatan pemodelan, yaitu CNN, Transformer, Transfer Learning, RNN/CNN-LSTM, Autoencoder, dan Non-Deep Learning.

## Tujuan dan Pertanyaan Proyek

Proyek ini bertujuan membangun model regresi yang memprediksi jumlah objek dari citra meja.

Pertanyaan yang ingin dijawab:

1. Seberapa baik berbagai keluarga model memprediksi jumlah delapan kelas objek pada citra meja?
2. Bagaimana perbandingan kesalahan prediksi, ketepatan susunan objek, ukuran model, dan latensi inferensi?
3. Model mana yang paling sesuai untuk dijadikan purwarupa inferensi satu bingkai?

## Dataset

Dataset berasal dari dua sesi yang disediakan untuk kasus Tim 19:

- Sesi label: `sesi-20261116-165743`
- Sesi kamera: `web-20261116-165748-8c1b`

Ringkasan data dan protokol:

| Komponen | Keterangan |
|---|---|
| Jumlah susunan | 30 susunan (S01–S30) |
| Kondisi pencahayaan | Lampu 0 dan 255 |
| Pengulangan | 2 kali |
| Jumlah kondisi | 120 |
| Ukuran citra awal | 1280 × 720 piksel |
| Area ROI | Meja A3 |
| Crop ROI | `(173, 116, 611, 355)` |
| Ukuran masukan model | 224 × 224 piksel |
| Jenis tugas | Regresi |
| Jumlah kelas | 8 kelas objek |

Delapan kelas objek yang diprediksi:

`botol`, `gelas`, `kotak pensil`, `kunci`, `spidol`, `gunting`, `ponsel`, dan `buku`.

Dataset tidak disertakan dalam repositori. Pengguna perlu memperoleh kedua sesi melalui sumber resmi pada kartu Kasus Tim di Data Science Workbench, kemudian menyiapkan berkas di direktori `data/` sesuai `data/MANIFEST.json` dan `data/CATATAN-SESI.md`.

Hash dataset yang digunakan dalam eksperimen:

`366c08fe1dd6031eb728073288512de8`

## Protokol Evaluasi

Pembagian data dilakukan berdasarkan susunan objek, bukan pembagian citra secara acak. Sebanyak 30 susunan diacak menggunakan seed 2026 menjadi tiga lipatan.

Untuk `LIPATAN=0`:

| Bagian | Jumlah susunan | Jumlah sampel |
|---|---:|---:|
| Latih | 16 | 384 |
| Validasi | 4 | 96 |
| Uji | 10 | 241 |

Data uji tidak digunakan dalam tabel komparasi validasi ini (`n_test=0`). Evaluasi data uji mengikuti ketentuan protokol dan hanya dilakukan pada tahap final.

Metrik yang digunakan meliputi:

- MAE: rata-rata kesalahan absolut prediksi.
- RMSE: akar rata-rata kuadrat kesalahan.
- R²: koefisien determinasi.
- Exact match: proporsi prediksi yang tepat untuk seluruh kelas sekaligus.

Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari tiga seed, jika tersedia.

Dokumen protokol lengkap: [`src/protokol/PROTOKOL.md`](src/protokol/PROTOKOL.md).

## Hasil Komparasi Model

Berikut ringkasan hasil validasi dari enam pendekatan model dan dua baseline.

| Model | MAE | RMSE | R² | Exact match |
|---|---:|---:|---:|---:|
| CNN | 0.2345 ± 0.0068 | 0.4502 ± 0.0205 | -0.1878 ± 0.1084 | — |
| Transformer | 0.3938 ± 0.0106 | 0.4601 ± 0.0140 | -0.2396 ± 0.0761 | — |
| Transfer Learning | 0.2799 ± 0.0383 | 0.4061 ± 0.0704 | 0.0158 ± 0.3271 | 0.0243 ± 0.0421 |
| RNN (CNN-LSTM) | 0.2421 ± 0.0086 | 0.4252 ± 0.0128 | -0.0588 ± 0.0643 | 0.0833 ± 0.1443 |
| Autoencoder | 0.3030 ± 0.0062 | 0.4367 ± 0.0101 | — | 0.0694 ± 0.0839 |
| Non-DL (Hist + HOG + Random Forest) | 0.2823 ± 0.0026 | 0.4296 ± 0.0009 | -0.0798 ± 0.0046 | 0.0000 ± 0.0000 |
| Baseline: tebak nol | 0.2190 | — | — | 0.0000 |
| Baseline: rata-rata latih | 0.4690 | — | — | 0.0000 |

Tanda `—` berarti nilai tidak tersedia pada ringkasan hasil yang digunakan. Baseline ditampilkan sebagai nilai tunggal, bukan rerata tiga seed.

**Interpretasi singkat:**

- CNN memperoleh MAE terendah di antara enam model yang dibandingkan.
- Baseline tebak nol memperoleh MAE 0.2190, sehingga masih lebih rendah daripada seluruh model terlatih pada tabel.
- Transfer Learning memperoleh RMSE terendah di antara enam model, tetapi variasi hasil antar-seed cukup besar.
- RNN memperoleh exact match tertinggi di antara model yang memiliki nilai tersebut pada tabel, tetapi ketepatan seluruh delapan kelas sekaligus masih rendah.

Laporan komparasi: [`reports/hasil_komparasi.md`](reports/hasil_komparasi.md).

Laporan tim: [`reports/tim.md`](reports/tim.md).

## Purwarupa B-min — Inferensi Satu Bingkai ROI Meja

Purwarupa menerima satu bingkai ROI meja A3 dengan bentuk masukan `[1, 3, 224, 224]` dan skala `0..1`, kemudian menghasilkan prediksi jumlah delapan kelas objek.

Implementasi tersedia pada [`purwarupa/hitung_meja.py`](purwarupa/hitung_meja.py).

**Model yang digunakan: RNN — CNN-LSTM (`123450085`)**

| Komponen | Hasil |
|---|---:|
| Berkas model | [`models/123450085/model.onnx`](models/123450085/model.onnx) |
| Ukuran ONNX | 916.0 KB |
| Latensi CPU median | 3.62 ms |
| Latensi CPU p90 | 4.04 ms |

Pengukuran dilakukan pada CPU laptop yang tercatat dalam `reports/ukuran_latensi_onnx.md`.

Pembanding pada perangkat yang sama:

| Model | Ukuran | Latensi median |
|---|---:|---:|
| RNN / CNN-LSTM | 916.0 KB | 3.62 ms |
| CNN | 1736.0 KB | 3.18 ms |
| Non-DL Random Forest | 1191 KB | 92.87 ms |

### Alasan Pemilihan Model Purwarupa

RNN dipilih untuk purwarupa dengan mempertimbangkan ukuran model yang lebih kecil dibandingkan CNN dan latensi CPU yang rendah. Pada validasi, model ini memperoleh exact match `0.0833 ± 0.1443`, yang menunjukkan bahwa prediksi seluruh delapan kelas secara bersamaan masih perlu ditingkatkan.

Pemilihan ini bukan berarti RNN memiliki akurasi terbaik. CNN memperoleh MAE `0.2345 ± 0.0068`, sedangkan RNN memperoleh `0.2421 ± 0.0086`. Baseline tebak nol bahkan memperoleh MAE `0.2190`. Hasil ini menunjukkan bahwa kemampuan prediksi jumlah objek masih perlu ditingkatkan.

### Cara Menjalankan Purwarupa

```bash
python purwarupa/hitung_meja.py --model models/123450085/model.onnx --citra <path_foto_atau_folder>
```

### Contoh Inferensi Data Validasi

Contoh berikut menggunakan lima bingkai validasi, bukan data uji. Inferensi dijalankan menggunakan `CPUExecutionProvider`.

| Indeks Val | Label sebenarnya | Prediksi dibulatkan | Latensi |
|---:|---|---|---:|
| 0 | 1 kunci, 1 spidol, 1 ponsel | Kosong | 4.18 ms |
| 24 | 1 kunci, 1 gunting | Kosong | 4.37 ms |
| 48 | 1 kotak pensil | 1 kunci | 5.03 ms |
| 72 | 1 buku | 1 buku | 4.59 ms |
| 95 | 1 buku | 1 buku | 3.68 ms |

Prediksi mentah delapan kelas dan rincian pengukuran tersedia pada catatan eksperimen anggota dan laporan tim.

## Keterbatasan

1. Jumlah susunan objek dalam dataset masih terbatas.
2. Model belum konsisten memprediksi seluruh delapan kelas secara tepat sekaligus.
3. Beberapa kelas objek masih memiliki kesalahan prediksi yang relatif tinggi.
4. Baseline tebak nol masih mengungguli model terlatih berdasarkan MAE pada hasil validasi.
5. Hasil validasi belum dapat dianggap sebagai gambaran performa pada data baru di luar distribusi dataset.
6. Pengukuran latensi dan ukuran model bergantung pada perangkat serta lingkungan pengujian.

## Anggota Tim

| NIM | Nama | Keluarga model |
|---|---|---|
| 123450007 | Devyna Sonya Palupi Sanjaya | CNN |
| 123450064 | Muhammad Hanif Dzaky | Transformer |
| 123450075 | Aliya Ammara Ananta | Transfer Learning |
| 123450085 | Juesi Apridelia Saragih | RNN / CNN-LSTM |
| 123450090 | Malika Azzahra | Autoencoder |

## Struktur Repositori

```text
src/
  common/              Komponen evaluasi dan protokol umum
  protokol/             Pemuat data dan dokumen protokol
data/                   Dataset lokal, tidak di-commit
models/                 Implementasi model anggota
results/                Metrik dan prediksi eksperimen
purwarupa/              Implementasi inferensi B-min
reports/
  hasil_komparasi.md    Komparasi hasil model
  tim.md                Laporan akhir tim
  ukuran_latensi_onnx.md
alat/                   Script pendukung analisis dan laporan
AI_LOG.md               Catatan penggunaan AI
run_all.py              Runner eksperimen
```

## Reproduksi Eksperimen

### 1. Persiapan repositori dan lingkungan

```bash
git clone https://github.com/devynaass/tablenumber-nineteen19.git
cd tablenumber-nineteen19

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install pytest
```

Pada Windows Git Bash, perintah aktivasi lingkungan dapat menggunakan:

```bash
source .venv/Scripts/activate
```

### 2. Persiapan dataset

Dataset harus diperoleh secara terpisah melalui sumber resmi pada kartu Kasus Tim. Siapkan data sesi kamera dan label di direktori `data/` sesuai petunjuk pada `data/MANIFEST.json` dan `data/CATATAN-SESI.md`.

Pastikan hash data sesuai dengan protokol:

`366c08fe1dd6031eb728073288512de8`

### 3. Pemeriksaan dan eksperimen

```bash
python -m pytest -q
python run_all.py --seeds 1 2 3
```

Runner menjalankan eksperimen model dan menghasilkan laporan komparasi runner di `reports/komparasi_tim.md`.

Untuk menyusun laporan ringkasan enam model dan baseline:

```bash
python alat/buat_hasil_komparasi.py
```

Hasil ringkasan tersedia di `reports/hasil_komparasi.md`.

**Catatan:** eksperimen penuh menjalankan ulang model dan dapat memperbarui berkas hasil di direktori `results/`. Pastikan dataset dan lingkungan sudah disiapkan sebelum menjalankannya.

## Referensi Proyek

- [Laporan Komparasi Model](reports/hasil_komparasi.md)
- [Laporan Tim](reports/tim.md)
- [Protokol Dataset dan Evaluasi](src/protokol/PROTOKOL.md)
- [Pengukuran Ukuran dan Latensi ONNX](reports/ukuran_latensi_onnx.md)
- [Catatan Penggunaan AI](AI_LOG.md)
- [Repositori GitHub Tim 19](https://github.com/devynaass/tablenumber-nineteen19)

---

Lisensi: MIT.

Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.