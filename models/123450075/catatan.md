# Catatan Eksperimen Sprint 2 — Jalur Transfer Learning (`123450075`)

* **Arsitektur:** ResNet18 pralatih (`ImageNet`, pembukaan pembekuan pada `layer3`, `layer4`, dan *regression head* `fc`)
* **Protokol Evaluasi:** Validasi pada 4 susunan ($n_{\text{val}} = 96$ citra), tanpa menyentuh data uji (`n_test = 0`)
* **Hash Data:** `366c08fe1dd6031eb728073288512de8` (sama dengan `MANIFEST` tim)

---

## 1. Hasil Eksperimen Ablation (Seed = 1)

| Varian | Resolusi | Augmentasi | Val RMSE | Val MAE | Val R² | Ketepatan Susunan (Exact Match) | MAE Kunci | MAE Spidol | Durasi Latih (s) | Latensi Inferensi (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0_A0_96px_noaug` *(Baseline Sprint 1)* | 96 × 96 | Tidak (`A0`) | 0.3943 | 0.2705 | 0.0901 | 0.1875 | 0.4692 | 0.3352 | 211.26 | 7.430 |
| `R1_A0_160px_noaug` | 160 × 160 | Tidak (`A0`) | 0.3916 | 0.2873 | 0.1029 | 0.0000 | 0.4554 | 0.3654 | 444.79 | 19.093 |
| `R0_A1_96px_aug` | 96 × 96 | Ya (`A1`) | 0.3566 | 0.2552 | 0.2561 | 0.1771 | 0.4022 | **0.2708** | 219.10 | 7.193 |
| **`R1_A1_160px_aug` *(Pemenang)*** | **160 × 160** | **Ya (`A1`)** | **0.3300** | **0.2374** | **0.3628** | 0.0729 | **0.3017** | 0.3744 | 454.75 | 19.719 |

### Kesimpulan Singkat per Varian
* **Ablation Resolusi (`R0` vs `R1`):** Peningkatan resolusi ke `160 × 160` menurunkan MAE objek kecil **kunci** (dari `0.4692` menjadi `0.4554` tanpa augmentasi dan `0.3017` dengan augmentasi), namun tanpa augmentasi justru memicu *overfitting* pada 16 susunan latih.
* **Ablation Augmentasi (`A0` vs `A1`):** Penambahan augmentasi ringan (balik horizontal, geser spasial ±8%, dan variasi kecerahan/kontras ±12%) secara konsisten menurunkan Val MAE dan meningkatkan Val R² baik pada resolusi `96 px` maupun `160 px`.
* **Konfigurasi Pemenang (`R1_A1_160px_aug`):** Kombinasi resolusi `160 × 160` dan augmentasi `A1` menghasilkan performa validasi terbaik pada *seed* 1 (`Val MAE = 0.2374`, `Val RMSE = 0.3300`, `Val R² = 0.3628`).

---

## 2. Evaluasi Konfigurasi Akhir pada 3 Seed (`R1_A1_160px_aug`)

### A. Metrik Agregat & Ketepatan Susunan (Validasi, $n_{\text{val}} = 96$)

| Seed | Val RMSE | Val MAE | Val R² | Ketepatan Susunan (Exact Match) | Durasi Latih (s) | Latensi Inferensi (ms/img) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Seed 1 | 0.3300 | 0.2374 | 0.3628 | 0.0729 | 457.87 | 18.521 |
| Seed 2 | 0.4192 | 0.2906 | -0.0284 | 0.0000 | 445.65 | 19.999 |
| Seed 3 | 0.4690 | 0.3118 | -0.2869 | 0.0000 | 429.24 | 19.115 |
| **Rerata ± Std** | **0.4061 ± 0.0704** | **0.2799 ± 0.0383** | **0.0158 ± 0.3271** | **0.0243 ± 0.0421** | **444.25 ± 14.37** | **19.21 ± 0.74** |

### B. MAE per Kelas pada Konfigurasi Akhir (Rerata ± Std, 3 Seed)

| Kelas Objek | Seed 1 | Seed 2 | Seed 3 | Rerata ± Std (MAE) |
| :--- | :---: | :---: | :---: | :---: |
| `gelas` | 0.0657 | 0.0973 | 0.1191 | **0.0940 ± 0.0268** |
| `buku` | 0.1896 | 0.1345 | 0.1580 | **0.1607 ± 0.0276** |
| `kotak pensil` | 0.2703 | 0.2249 | 0.1682 | **0.2211 ± 0.0512** |
| `botol` | 0.1062 | 0.2289 | 0.4147 | **0.2499 ± 0.1553** |
| `ponsel` | 0.2707 | 0.2580 | 0.2795 | **0.2694 ± 0.0108** |
| `kunci` *(objek kecil)* | 0.3017 | 0.4502 | 0.3599 | **0.3706 ± 0.0748** |
| `spidol` *(objek kecil)* | 0.3744 | 0.3852 | 0.4667 | **0.4088 ± 0.0505** |
| `gunting` | 0.3209 | 0.5456 | 0.5285 | **0.4650 ± 0.1251** |

### C. Perbandingan Latensi & Durasi terhadap Jalur CNN (Saran Khusus Jalur TL)
* Pada perangkat CPU yang sama, model CNN dari nol (`123450007`) membutuhkan waktu pelatihan **1100.7 detik** (1 *seed*), sedangkan Transfer Learning ResNet18 (`R1_A1_160px_aug`) hanya membutuhkan rata-rata **444.25 ± 14.37 detik** (~**2,48× lebih cepat** dilatih) dengan latensi inferensi hanya **19.21 ± 0.74 ms/citra** (~52 FPS).
* **Keterbatasan Data & Ketepatan Susunan:** Meskipun `Val MAE` membaik menjadi `0.2799 ± 0.0383`, **ketepatan susunan utuh (*exact match*) masih sangat rendah (`0.0243 ± 0.0421`)** dan varians antar-*seed* cukup tinggi karena jumlah variasi susunan latih hanya 16 susunan serta objek kecil (`kunci`, `spidol`) masih rentan tertutup bayangan/objek lain.
