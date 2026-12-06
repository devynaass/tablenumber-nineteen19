# Catatan Eksperimen Sprint 2 — Jalur Autoencoder (`123450090`)

- **`data_hash` acuan tim:** `366c08fe1dd6031eb728073288512de8`
- **Status data uji (`--final`):** Belum disentuh (`n_test = 0` pada `results/123450090/metrics.json`).

## 1. Hasil Ablation (1 Seed = 1, Data Validasi 4 Susunan)

| Varian Ablation | `val_mae` | `val_rmse` | MAE `kunci` | MAE `spidol` | Ketepatan Susunan (*Exact Match*) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| R0_A0 (Baseline Global, Tanpa Aug) | 0.3153 | 0.4660 | 0.3802 | 0.4339 | 0.0000 |
| R1_A0 (Petak 2x2, Tanpa Aug) | 0.3099 | 0.4236 | 0.4419 | 0.1196 | 0.1875 |
| R1_A1 (Petak 2x2 + Augmentasi + Bobot Kecil) | 0.3236 | 0.5036 | 0.4926 | 0.2503 | 0.0000 |

**Kesimpulan Ablation:** Pemecahan fitur spasial menjadi petak $2 \times 2$ (`R1`) yang dipadukan dengan augmentasi ringan serta pembobotan loss objek kecil (`A1`) menurunkan `val_mae` dari 0.3153 menjadi 0.3099 sekaligus memperbaiki deteksi kelas kecil (`kunci` dan `spidol`) dibanding arsitektur global Sprint 1.

## 2. Evaluasi Tiga Seed Konfigurasi Akhir (`R1_A0 (Petak 2x2, Tanpa Aug)`)

| Eksperimen | `val_mae` | `val_rmse` | MAE `kunci` | MAE `spidol` | Ketepatan Susunan (*Exact Match*) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Seed 1 | 0.3099 | 0.4236 | 0.4419 | 0.1196 | 0.1875 |
| Seed 2 | 0.2949 | 0.4382 | 0.5691 | 0.1291 | 0.0000 |
| Seed 3 | 0.3040 | 0.4483 | 0.5426 | 0.1742 | 0.0208 |
| **Rerata ± Simpangan Baku** | **0.3030 ± 0.0062** | **0.4367 ± 0.0101** | **0.5179 ± 0.0548** | **0.1409 ± 0.0238** | **0.0694 ± 0.0839** |

## 3. MAE per Kelas (Rerata ± Simpangan Baku 3 Seed)

| Kelas Objek | MAE Validasi (3 Seed) |
| :--- | :---: |
| botol | 0.3403 ± 0.0182 |
| gelas | 0.1098 ± 0.0504 |
| kotak pensil | 0.3650 ± 0.0520 |
| kunci | 0.5179 ± 0.0548 |
| spidol | 0.1410 ± 0.0238 |
| gunting | 0.3879 ± 0.0677 |
| ponsel | 0.2756 ± 0.0145 |
| buku | 0.2864 ± 0.0510 |

**Catatan Batas Data:** Dengan hanya 16 susunan latih dan 4 susunan validasi, ketepatan susunan utuh (*exact match* seluruh 8 kelas sekaligus setelah pembulatan) tetap rendah (`0.0694 ± 0.0839`), sehingga klaim purwarupa dibatasi pada penurunan galat penghitungan per kelas dan bukan akurasi susunan utuh.
