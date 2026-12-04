# Catatan Jalur RNN (NIM 123450085)

Semua angka diambil dari `riwayat_latih.csv` dan hasil evaluasi resmi `src.common.evaluate`. Data: `LIPATAN=0` (16 susunan latih / 384 citra, 4 susunan validasi / 96 citra) melalui `src.protokol.data.muat()`. Data uji belum disentuh (`--final` tidak dijalankan pada Sprint 2).

## 1. Penyempurnaan dari Sprint 1 & Arsitektur

- **Sprint 1:** `StripCNN` (3→32→64 dengan `AdaptiveAvgPool2d((1, 1))`) + 1-layer LSTM (`hn[-1]`), dilatih 5 epoch dengan `MSELoss`, tanpa normalisasi latih, regularisasi, maupun augmentasi (`val_mae = 0.5132`, `val_rmse = 0.6613`, `val_r2 = -1.5588`, ketepatan susunan `0.0000`).
- **Sprint 2:** Disempurnakan menjadi `PatchCNN` (`3 → 32 → 64 → 96` kanal dengan `BatchNorm2d`, `ReLU`, `MaxPool2d`, dan `AdaptiveAvgPool2d((1, 4))` pada mode `strip` atau `(1, 2)` pada mode `petak2x2`) + **Bidirectional LSTM/GRU** (`num_layers=1`, `hidden_dim=64`) + *mean pooling* seluruh urutan + `Dropout(0.3)` + `Linear(64, 8)` + `Softplus` (menjamin keluaran jumlah objek $\ge 0$). Normalisasi mean/std per kanal dihitung hanya dari data latih. Jumlah parameter konfigurasi akhir (`strip`, Bi-LSTM `hidden_dim=64`): **232.360 parameter**.

## 2. Optimizer dan Alasannya

**AdamW** (`lr = 1e-3`, `weight_decay = 1e-4`) dengan penjadwalan **CosineAnnealingLR** (`T_max = 40` epoch), `batch_size = 16`, fungsi loss **L1Loss**, dan *early stopping* (`patience = 15`).

Alasan: laju belajar adaptif AdamW mempercepat konvergensi dalam batas anggaran komputasi CPU laptop ($\le 20$ menit/run). Pemisahan *weight decay* pada AdamW bekerja efektif menahan *overfitting* pada himpunan latih yang hanya berisi 16 susunan, jadwal cosine menstabilkan pembaruan bobot menjelang akhir pelatihan, dan `L1Loss` mengoptimalkan metrik utama MAE secara langsung.

## 3. Regularisasi

- `Weight decay` (`AdamW`, `1e-4`)
- `Dropout` (`0.3`) sebelum lapisan linear akhir
- Augmentasi data latih saja: variasi kecerahan ($\pm 0{,}10$) dan kontras ($0{,}75\text{--}1{,}25$) untuk meniru variasi lampu `0` vs `255`, serta geser acak $\pm 8$ piksel (tanpa *flip* pada konfigurasi akhir sesuai `src/protokol/PROTOKOL.md`)
- *Early stopping* berbasis `val_mae` terbaik (`patience = 15`) dengan pemulihan bobot terbaik

## 4. Pencarian Hyperparameter (Seed 1)

| Run | Konfigurasi | val_mae | val_rmse | val_r2 | Ketepatan susunan | Epoch terbaik | Durasi (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `strip`, Bi-LSTM (`h=64`), `L1`, `lr=1e-3` | **0.2329** | **0.4203** | **-0.0338** | 0.0000 | 3 | 339.4 |
| 2 | `strip`, Bi-LSTM (`h=64`), `MSE`, `lr=1e-3` | 0.2621 | 0.4318 | -0.0910 | 0.2500 | 31 | 772.6 |
| 3 | `petak2x2`, Bi-LSTM (`h=64`), `L1`, `lr=1e-3` | 0.2579 | 0.4697 | -0.2912 | 0.0208 | 19 | 673.7 |
| 4 | `petak2x2`, Bi-GRU (`h=96`), `L1`, `lr=5e-4` | 0.2293 | 0.4517 | -0.1941 | 0.0000 | 6 | 403.0 |

Konfigurasi **Run 1 (`224×224`, `strip`, Bi-LSTM `h=64`, `L1`, `lr=1e-3`)** dipilih sebagai konfigurasi akhir karena menghasilkan `val_rmse` terendah (`0.4203`), `val_r2` terbaik (`-0.0338`), `val_mae` kompetitif (`0.2329`, mengungguli baseline non-DL tim `0.2944`), sekaligus menjaga identitas arsitektur strip horizontal jalur RNN dengan waktu latih stabil (~5,5 menit di CPU).

## 5. Ablation (Seed 1)

### Ablation 1: Resolusi 96×96 vs 224×224 (`R0` vs `R1`, utama)
*(Catatan: `src.protokol.data.muat()` secara baku menghasilkan citra 224×224, sehingga `R0` 96×96 diuji melalui downsampling bilinear untuk mengamati dampak hilangnya detail piksel objek kecil.)*

| Varian | Perintah | val_mae | val_rmse | MAE Kunci | MAE Spidol | Ketepatan susunan | Durasi (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| R0 (96×96 `strip`) | `--seed 1 --ukuran 96 --mode strip` | 0.2238 | 0.4206 | 0.4928 | 0.2508 | 0.0104 | 59.1 |
| R1 (224×224 `strip`) | `--seed 1 --ukuran 224 --mode strip` | 0.2329 | 0.4203 | 0.4917 | 0.2513 | 0.0000 | 339.4 |

**Kesimpulan:** Resolusi 96×96 memberi `val_mae` sedikit lebih rendah dan 5,7× lebih cepat (`0.2238` vs `0.2329`), sedangkan 224×224 sedikit lebih baik pada objek kecil `kunci` (`0.4917` vs `0.4928`) dan `val_rmse`, namun keduanya masih kesulitan pada kelas kecil dengan `kunci` tetap menjadi MAE tertinggi (~0.49).

### Ablation 2: Representasi Urutan & Sel RNN (`strip` vs `petak2x2`, LSTM vs GRU)

| Varian | Perintah | val_mae | val_rmse | val_r2 | Ketepatan susunan | Durasi (s) |
|---|---|---:|---:|---:|---:|---:|
| `strip` + Bi-LSTM (`h=64`, `lr=1e-3`) | `--seed 1 --mode strip --rnn-type lstm` | 0.2329 | 0.4203 | -0.0338 | 0.0000 | 339.4 |
| `petak2x2` + Bi-LSTM (`h=64`, `lr=1e-3`) | `--seed 1 --mode petak2x2 --rnn-type lstm` | 0.2579 | 0.4697 | -0.2912 | 0.0208 | 673.7 |
| `petak2x2` + Bi-GRU (`h=96`, `lr=5e-4`) | `--seed 1 --mode petak2x2 --rnn-type gru --hidden-dim 96 --lr 5e-4` | 0.2293 | 0.4517 | -0.1941 | 0.0000 | 403.0 |

**Kesimpulan:** Mode `strip` dengan Bi-LSTM menghasilkan `val_rmse` dan `val_r2` paling stabil (`0.4203` dan `-0.0338`), sedangkan `petak2x2` baru menyaingi `val_mae` setelah sel diganti menjadi Bi-GRU berkapasitas lebih besar (`0.2293`), dengan `val_rmse` yang tetap lebih tinggi (`0.4517`).

### Ablation 3: Fungsi Loss (`L1` vs `MSE`) dan Augmentasi Flip Horizontal

| Varian | Perintah | val_mae | val_rmse | Ketepatan susunan | Durasi (s) |
|---|---|---:|---:|---:|---:|
| `strip` LSTM, Loss `L1` | `--seed 1 --mode strip --loss l1` | 0.2329 | 0.4203 | 0.0000 | 339.4 |
| `strip` LSTM, Loss `MSE` | `--seed 1 --mode strip --loss mse` | 0.2621 | 0.4318 | 0.2500 | 772.6 |
| `petak2x2` LSTM, aug tanpa flip | `--seed 1 --mode petak2x2` | 0.2579 | 0.4697 | 0.0208 | 644.8 |
| `petak2x2` LSTM, aug + flip | `--seed 1 --mode petak2x2 --flip` | 0.2455 | 0.4480 | 0.0000 | 515.2 |

**Kesimpulan:** Loss `L1` menurunkan `val_mae` lebih besar dibanding `MSE` (`0.2329` vs `0.2621`), sementara penambahan *flip* horizontal pada `petak2x2` menurunkan `val_mae` (`0.2455` vs `0.2579`) namun tidak dipakai di konfigurasi akhir agar patuh pada `PROTOKOL.md`.

### MAE per Kelas & Ketepatan Susunan (Pembanding Varian Utama, Seed 1)

| Kelas | R0 (96px `strip` L1) | R1 Akhir (224px `strip` L1) | `strip` MSE | `petak2x2` GRU L1 | `petak2x2` LSTM + Flip |
|---|---:|---:|---:|---:|---:|
| botol | 0.0149 | 0.0186 | 0.4288 | 0.0673 | 0.3109 |
| gelas | 0.0078 | 0.0083 | 0.0304 | 0.0020 | 0.0027 |
| kotak pensil | 0.2507 | 0.2511 | 0.2725 | 0.2503 | 0.2517 |
| kunci | 0.4928 | 0.4917 | 0.6144 | 0.5089 | 0.4948 |
| spidol | 0.2508 | 0.2513 | 0.1434 | 0.2516 | 0.2500 |
| gunting | 0.3001 | 0.3583 | 0.2068 | 0.2516 | 0.3000 |
| ponsel | 0.2727 | 0.2963 | 0.3003 | 0.2505 | 0.2840 |
| buku | 0.2005 | 0.1874 | 0.1000 | 0.2525 | 0.0702 |
| **Rata-rata (`val_mae`)** | **0.2238** | **0.2329** | **0.2621** | **0.2293** | **0.2455** |
| **Ketepatan susunan** | **0.0104** | **0.0000** | **0.2500** | **0.0000** | **0.0000** |

## 6. Hasil 3 Seed Konfigurasi Akhir

Dijalankan pada konfigurasi bawaan [run.py](run.py) (`224×224`, `strip`, Bi-LSTM `hidden_dim=64`, `L1Loss`, `AdamW lr=1e-3`, `wd=1e-4`, `dropout=0.3`, augmentasi geser + kecerahan/kontras tanpa flip):

```bash
python models/123450085/run.py --seed 1
python models/123450085/run.py --seed 2
python models/123450085/run.py --seed 3
```

| Seed | val_mae | val_rmse | val_r2 | Ketepatan susunan | Epoch terbaik | Durasi (s) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0.2329 | 0.4203 | -0.0338 | 0.0000 | 3 | 318.0 |
| 2 | 0.2498 | 0.4398 | -0.1318 | 0.0000 | 2 | 298.1 |
| 3 | 0.2437 | 0.4156 | -0.0107 | 0.2500 | 3 | 330.4 |
| **Rerata ± Simpangan Baku** | **0.2421 ± 0.0086** | **0.4252 ± 0.0128** | **-0.0588 ± 0.0643** | **0.0833 ± 0.1443** | — | **315.5 ± 16.3** |

MAE per kelas rata-rata 3 seed konfigurasi akhir: `gelas` (`0.0160 ± 0.0112`), `botol` (`0.1016 ± 0.0779`), `buku` (`0.1949 ± 0.0674`), `kotak pensil` (`0.2526 ± 0.0019`), `spidol` (`0.2530 ± 0.0021`), `ponsel` (`0.2804 ± 0.0225`), `gunting` (`0.3213 ± 0.0472`), dan `kunci` (`0.5173 ± 0.0248`).

### Pembanding Baseline & Batas Data

| Model | val_mae | val_rmse | val_r2 | Ketepatan susunan |
|---|---:|---:|---:|---:|
| Baseline non-DL tim (seed 1) | 0.2944 | 0.4101 | 0.0159 | — |
| CNN-LSTM Sprint 1 (seed 1) | 0.5132 | 0.6613 | -1.5588 | 0.0000 |
| **CNN-LSTM Sprint 2 (rerata 3 seed)** | **0.2421 ± 0.0086** | **0.4252 ± 0.0128** | **-0.0588 ± 0.0643** | **0.0833 ± 0.1443** |

**Batas data & kehati-hatian klaim:** Penyempurnaan Sprint 2 berhasil memangkas `val_mae` dari `0.5132` menjadi `0.2421 ± 0.0086` dan melampaui `val_mae` baseline non-DL tim (`0.2944`). Namun, karena himpunan latih hanya memuat 16 susunan dan validasi `LIPATAN=0` hanya memuat 4 susunan (`96` frame), `val_r2` masih sedikit negatif dan ketepatan susunan utuh hanya mencapai `0.0833 ± 0.1443` (seed 1 dan 2 masih `0.0000`, hanya seed 3 yang tepat pada 1 dari 4 susunan validasi). Oleh karena itu, purwarupa belum dapat diklaim akurat secara penuh dari angka `val_mae` saja tanpa menyebut ketepatan susunan dan kesulitan deteksi objek kecil seperti `kunci` (`MAE 0.5173`).
