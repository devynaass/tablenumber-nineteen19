# Catatan Eksperimen Sprint 2 — Pembanding Non-Deep Learning (`nondl` / `baseline`)

* **Model:** `RandomForestRegressor` multi-keluaran (`n_estimators=300`, `min_samples_leaf=2`)
* **Protokol Evaluasi:** Validasi pada 4 susunan ($n_{\text{val}} = 96$ citra), tanpa menyentuh data uji (`n_test = 0`)
* **Hash Data:** `366c08fe1dd6031eb728073288512de8` (sama dengan `MANIFEST` tim)

---

## 1. Hasil Eksperimen Ablation Fitur (Seed = 1)

| Varian Fitur | Dimensi | Val RMSE | Val MAE | Val R² | Exact Match | MAE Kunci | MAE Spidol | Durasi Latih (s) | Latensi (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `F0_hist_only` *(Histogram RGB)* | 48 | 0.4450 | 0.3127 | -0.1588 | 0.0521 | 0.5224 | 0.2892 | 3.23 | 90.57 |
| `F1_hog_only` *(HOG 112×112)* | 1.296 | 0.4448 | 0.2955 | -0.1578 | 0.0000 | 0.5055 | **0.2494** | 9.59 | 91.95 |
| **`F2_hist_hog` *(Pemenang)*** | **1.344** | **0.4301** | **0.2811** | **-0.0824** | 0.0000 | **0.4988** | 0.2505 | **11.65** | **93.07** |
| `F3_hist_hsv_hog_edge` *(RGB+HSV+HOG+Sobel)* | 1.424 | 0.4353 | 0.2832 | -0.1087 | 0.0000 | 0.5081 | 0.2499 | 18.91 | 102.23 |

### Kesimpulan Singkat Ablation Fitur
* Fitur warna saja (`F0_hist_only`) memiliki galat tertinggi (`Val MAE = 0.3127`) karena tidak menangkap batas bentuk objek.
* Fitur bentuk saja (`F1_hog_only`) memperbaiki prediksi objek memanjang seperti `spidol` (`MAE = 0.2494`), namun kehilangan informasi kontras warna objek terhadap alas meja.
* **Kombinasi `F2_hist_hog` (1.344 fitur)** menghasilkan performa terbaik (`Val MAE = 0.2811`, `Val RMSE = 0.4301`, `Val R² = -0.0824`), sedangkan penambahan fitur HSV dan grid tepi Sobel (`F3`) justru menambah dimensi tanpa perbaikan akurasi pada 384 citra latih.

---

## 2. Evaluasi Konfigurasi Akhir pada 3 Seed (`F2_hist_hog`)

### A. Metrik Agregat & Ketepatan Susunan (Validasi, $n_{\text{val}} = 96$)

| Seed | Val RMSE | Val MAE | Val R² | Exact Match | Durasi Latih (s) | Latensi Inferensi (ms/img) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Seed 1 | 0.4301 | 0.2811 | -0.0824 | 0.0000 | 10.86 | 87.18 |
| Seed 2 | 0.4301 | 0.2853 | -0.0826 | 0.0000 | 11.18 | 85.49 |
| Seed 3 | 0.4285 | 0.2806 | -0.0745 | 0.0000 | 10.81 | 86.39 |
| **Rerata ± Std** | **0.4296 ± 0.0009** | **0.2823 ± 0.0026** | **-0.0798 ± 0.0046** | **0.0000 ± 0.0000** | **10.95 ± 0.20** | **86.35 ± 0.84** |

### B. MAE per Kelas pada Konfigurasi Akhir (Rerata ± Std, 3 Seed)

| Kelas Objek | Seed 1 | Seed 2 | Seed 3 | Rerata ± Std (MAE) |
| :--- | :---: | :---: | :---: | :---: |
| `gelas` | 0.0186 | 0.0191 | 0.0210 | **0.0196 ± 0.0013** |
| `botol` | 0.1925 | 0.2183 | 0.2013 | **0.2040 ± 0.0131** |
| `spidol` *(objek kecil)* | 0.2505 | 0.2495 | 0.2471 | **0.2490 ± 0.0017** |
| `kotak pensil` | 0.2563 | 0.2587 | 0.2579 | **0.2576 ± 0.0012** |
| `gunting` | 0.3342 | 0.3144 | 0.3097 | **0.3194 ± 0.0130** |
| `buku` | 0.3497 | 0.3542 | 0.3467 | **0.3502 ± 0.0038** |
| `ponsel` | 0.3482 | 0.3747 | 0.3650 | **0.3626 ± 0.0134** |
| `kunci` *(objek kecil)* | 0.4988 | 0.4937 | 0.4959 | **0.4961 ± 0.0026** |

### C. Peran sebagai Batas Bawah Komparasi & Kelayakan Purwarupa
* **Stabilitas Tinggi:** Varians antar-*seed* sangat kecil (`Val MAE = 0.2823 ± 0.0026`, `Val RMSE = 0.4296 ± 0.0009`) dan waktu pelatihan hanya **10,95 detik**, sehingga sangat kokoh sebagai **batas bawah (*lower bound*) komparasi** seluruh jalur *deep learning*.
* **Batas Kemampuan:** Nilai `Val R²` masih negatif (`-0.0798 ± 0.0046`), `Exact Match = 0.0000`, dan MAE pada objek kecil `kunci` mencapai `0.4961` (lebih buruk dari Transfer Learning ResNet18 yang mencapai `Val MAE = 0.2799 ± 0.0383` dan `Val RMSE = 0.4061 ± 0.0704`), sehingga jalur *deep learning* tetap direkomendasikan sebagai jalur utama purwarupa.
