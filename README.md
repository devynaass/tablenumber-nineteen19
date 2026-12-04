# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir):

   ```bash
   git clone https://github.com/devynaass/tablenumber-nineteen19.git
   cd tablenumber-nineteen19
   pip install -r requirements.txt
   python run_all.py
   ```

## Perintah Reproduksi

Untuk mengunduh dan mereproduksi seluruh alur evaluasi model serta tabel komparasi:

```bash
git clone https://github.com/devynaass/tablenumber-nineteen19.git
cd tablenumber-nineteen19
pip install -r requirements.txt
python run_all.py
```

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

## Purwarupa B-min (Inferensi Satu Bingkai ROI Meja)

Purwarupa kasus Tim 19 menerima **1 bingkai ROI meja A3 (`[1, 3, 224, 224]`, skala `0..1`)** dan menghasilkan **8 angka jumlah objek** (`botol`, `gelas`, `kotak pensil`, `kunci`, `spidol`, `gunting`, `ponsel`, `buku`) melalui [purwarupa/hitung_meja.py](purwarupa/hitung_meja.py).

- **Jalur terpilih:** **RNN — CNN-LSTM (`123450085`)** pada [models/123450085/model.onnx](models/123450085/model.onnx)
- **Ukuran berkas ONNX:** `916.0 KB`
- **Latensi inferensi CPU (1 bingkai):** `3.62 ms` median (`4.04 ms` p90), diukur di CPU `LAPTOP-0GEJNLUC | AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD | 16 core` (`reports/ukuran_latensi_onnx.md`)
- **Pembanding terukur (CPU yang sama):** CNN (`models/123450007/model.onnx`) berukuran `1736.0 KB` dengan latensi `3.18 ms` median (`3.86 ms` p90); Non-DL (`rf_seed1.joblib`) berukuran `1191 KB` dengan latensi `92.87 ms`.

### Alasan Pemilihan Jalur
Dari evaluasi 3 seed pada data validasi (`LIPATAN=0`), jalur **RNN (`123450085`)** dipilih untuk purwarupa karena memberi keseimbangan terbaik antara akurasi, ketepatan susunan, ukuran model, dan kecepatan CPU: `val_mae` mencapai **`0.2421 ± 0.0086`** (melampaui baseline non-DL tim `0.2944` dan hampir setara dengan CNN `0.234 ± 0.007`), **ketepatan susunan lebih baik dari CNN (`0.0833 ± 0.1443` vs `0.000 ± 0.000`)**, ukuran berkas **hampir 2× lebih ringan (`916.0 KB` vs `1736.0 KB`)**, serta latensi CPU **`3.62 ms`/bingkai** yang jauh di bawah anggaran 500 ms. Secara jujur, ketepatan susunan utuh seluruh 8 kelas sekaligus masih rendah (`0.0833 ± 0.1443`) karena jumlah susunan latih terbatas (16 susunan) dan objek kecil seperti `kunci` (`MAE 0.5173 ± 0.0248`) masih sering meleset.

### Cara Menjalankan Purwarupa
```bash
python purwarupa/hitung_meja.py --model models/123450085/model.onnx --citra <path_foto_atau_folder>
```

### Contoh Inferensi Data Validasi (5 Bingkai, Bukan Data Uji)
Dijalankan dengan `models/123450085/model.onnx` (`CPUExecutionProvider`) pada 5 bingkai dari himpunan validasi `LIPATAN=0`:

| Indeks Val | Label Sebenarnya (Kartu Susunan) | Prediksi ONNX (Dibulatkan) | Prediksi Mentah (8 kelas) | Latensi (ms) | Status |
|---:|---|---|---|---:|---|
| 0 | 1 kunci, 1 spidol, 1 ponsel | kosong | `0.12, 0.01, 0.00, 0.30, 0.01, 0.04, 0.01, 0.08` | 4.18 | Beda |
| 24 | 1 kunci, 1 gunting | kosong | `0.06, 0.01, 0.00, 0.48, 0.01, 0.01, 0.01, 0.03` | 4.37 | Beda |
| 48 | 1 kotak pensil | 1 kunci | `0.05, 0.00, 0.00, 0.59, 0.00, 0.01, 0.01, 0.02` | 5.03 | Beda |
| 72 | 1 buku | 1 buku | `0.23, 0.09, 0.01, 0.40, 0.02, 0.30, 0.14, 0.56` | 4.59 | Cocok |
| 95 | 1 buku | 1 buku | `0.22, 0.09, 0.01, 0.40, 0.02, 0.30, 0.14, 0.56` | 3.68 | Cocok |

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
