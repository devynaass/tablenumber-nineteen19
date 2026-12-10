# Laporan Tim 19 · Sprint 2

> Semua angka diambil dari berkas di `results/` dan catatan evaluasi hasil komparasi (`LIPATAN=0`), ditulis sebagai rerata ± simpangan baku (3 seed)[cite: 1]. Bagian yang berisi tafsiran diberi label **Dugaan**.

## Ringkasan

- **Kasus:** regresi jumlah 8 kelas objek di area kertas meja.
- **Temuan Sprint 2:** dengan resolusi hingga 224 px (CNN & RNN), 160 px (Transfer Learning), augmentasi posisi/kecerahan, serta loss L1 pada 3 seed, MAE per kelas jalur terbaik (**CNN**) mencapai **0,2345 ± 0,0068** dibanding penebak rata-rata latih **0,4690** (meski masih lebih tinggi dari penebak nol **0,2190**)[cite: 1]. Kunci dan spidol masih sulit diprediksi secara konsisten (pada RNN MAE kunci **0,5173 ± 0,0248**; pada Autoencoder MAE kunci **0,4419** dan spidol **0,1196** di konfigurasi terbaiknya). Ketepatan susunan (*exact match*) terbaik dicapai oleh **RNN** sebesar **0,0833 ± 0,1443** (sedangkan pada CNN bernilai **0**)[cite: 1].

## Protokol

- Split per susunan: 16 susunan latih, 4 susunan validasi (96 citra, `LIPATAN=0`, hash acuan `366c08fe1dd6031eb728073288512de8`), 10 susunan uji[cite: 1].
- Uji 10 susunan **belum dievaluasi** (`n_test = 0`)[cite: 1]. `--final` tidak dipakai *(catatan: sempat dijalankan sekali pada CNN setelah konfigurasi dikunci, namun angkanya tidak dipakai dan telah ditarik kembali dari artefak)*.
- Input: ROI kertas, ukuran dasar **96 px** (diuji hingga **160 px** pada TL dan **224 px** pada CNN, RNN, serta Transformer). Keluaran: 8 nilai regresi (jumlah per kelas).
- Metrik utama: MAE per kelas. Pendukung: RMSE, R², ketepatan susunan (*exact match*), dan MAE per kelas objek[cite: 1]. R² diabaikan sebagai penentu utama karena nilainya cenderung negatif pada mayoritas model akibat kecilnya varians data validasi dan dominasi label nol (sehingga galat lebih besar daripada prediktor konstan rata-rata)[cite: 1].
- Seed 1, 2, 3[cite: 1].
- Baseline starter dilewati/digantikan oleh perhitungan langsung (`tebak nol` dan `rata-rata latih`) lewat `alat/komparasi.py`[cite: 1].
- Data Sprint 1 dipakai apa adanya, tanpa pengambilan data ulang.

## Hasil

Sumber angka: `results/123450007/metrics_seed*.json`, `results/123450064/experiments/final-seed*/metrics.json`, `results/123450075/sprint2_summary.json`, `models/123450085/catatan.md`, `models/123450090/catatan.md`, `results/nondl/sprint2_summary.json`, serta `alat/komparasi.py` (direkap dalam `hasil_komparasi.md`)[cite: 1].

### Perbandingan jalur

| Jalur | MAE per kelas (rerata ± sb) | Ketepatan susunan (*Exact match*) | Parameter / Ukuran | Latensi (ms) |
|---|---|---|---|---|
| Penebak (rerata data latih) | 0,4690 | 0,0000 | - | - |
| Penebak (tebak nol) | 0,2190 | 0,0000 | - | - |
| Non-DL (Hist + HOG + Random Forest) | 0,2823 ± 0,0026 | 0,0000 ± 0,0000 | — | 86,35 ± 0,84 ms |
| CNN (loss L1, 224 px) | **0,2345 ± 0,0068** | 0,0000 | 1.736 KB (ONNX) | **8,17 ms** |
| RNN (PatchCNN + Bi-LSTM, 224 px) | 0,2421 ± 0,0086 | **0,0833 ± 0,1443** | — | — |
| TL (ResNet18, 160 px + aug) | 0,2799 ± 0,0383 | 0,0243 ± 0,0421 | — | 19,21 ± 0,74 ms |
| Autoencoder (Petak 2×2, R1_A0) | 0,3030 ± 0,0062 | 0,0694 ± 0,0839 | — | — |
| Transformer Encoder | 0,3938 ± 0,0106 | — | — | — |

### Ablation

| Jalur | Variasi (Seed 1) | MAE (rerata ± sb / Seed 1) | Selisih dari konfigurasi dasar |
|---|---|---|---|
| Non-DL | F0 (hist_only), F1 (hog_only), F3 (hist_hsv_hog_edge) → F2 (hist_hog) | Pemenang: 0,2811 (Seed 1) / 0,2823 ± 0,0026 (3 seed) | — |
| CNN | resolusi 112 px → 224 px | 0,247 → 0,228 | -0,019 |
| CNN | tanpa augmentasi → + augmentasi | 0,280 → 0,277 | -0,003 |
| CNN | Non-DL vs CNN (perbandingan pembimbing) | 0,281 → 0,228 | -0,053 |
| RNN | resolusi 96×96 px → 224×224 px + PatchCNN-BiLSTM + L1 + Aug | 0,5132 (Sprint 1) → 0,2421 ± 0,0086 | -0,2711 |
| TL (ResNet18) | resolusi 96 px → 160 px + augmentasi (R1_A1_160px_aug) | 0,2799 ± 0,0383 (3 seed) | — |
| Autoencoder | Global 2×2 (R0_A0) → Petak 2×2 tanpa aug (R1_A0) | 0,3153 → 0,3099 | -0,0054 |
| Autoencoder | Petak 2×2 tanpa aug (R1_A0) → + aug geser (R1_A1) | 0,3099 → 0,3236 | +0,0137 |

### MAE objek kecil

| Jalur | Kunci | Spidol | Gelas |
|---|---|---|---|
| Penebak | — | — | — |
| CNN | — | — | — |
| RNN (3 seed) | 0,5173 ± 0,0248 | — | — |
| Autoencoder (Seed 1, R1_A0) | 0,4419 | 0,1196 | — |
| Non-DL | — | — | — |

### Pembanding COCO (tanpa pelatihan)

Tidak dikerjakan di Sprint 2.

## Analisis

**Data kecil vs arsitektur**
- Fakta: selisih MAE antar dua jalur DL terbaik (**CNN** `0,2345 ± 0,0068` dan **RNN** `0,2421 ± 0,0086`) hanya **0,0076**, lebih kecil daripada simpangan baku antar seed pada RNN (`0,0086`) maupun TL (`0,0383`)[cite: 1]. Sementara itu, arsitektur berkapasitas besar seperti **Transformer Encoder** justru menghasilkan MAE terburuk (`0,3938 ± 0,0106`), dan baseline **tebak nol** (`0,2190`) masih lebih rendah dari seluruh model terlatih[cite: 1].
- Dugaan: batas utama performa saat ini terletak pada jumlah data latih yang sangat kecil (16 susunan latih) dan dominasi label bernilai nol, bukan pada kompleksitas arsitektur. Arsitektur besar seperti Transformer mudah mengalami *overfitting* pada sampel terbatas.

**Objek kecil**
- Fakta: pada jalur RNN, MAE kelas **kunci** mencapai **0,5173 ± 0,0248** (jauh di atas MAE rerata seluruh kelas sebesar `0,2421`), dan pada Autoencoder MAE kunci mencapai **0,4419** (sementara spidol **0,1196** pada konfigurasi Petak 2×2). Pada ablation CNN, menaikkan resolusi dari 112 px ke 224 px menurunkan MAE dari **0,247** menjadi **0,228**.
- Dugaan: di resolusi rendah (96–112 px) objek kecil seperti kunci hanya tersisa beberapa piksel sehingga fitur visualnya hilang saat *downsampling*. Hasil ablation resolusi pada CNN (112 → 224 px) dan RNN (96 → 224 px) **mendukung** dugaan ini, meskipun keterbatasan jumlah sampel latih membuat deteksi kunci tetap belum stabil.

**Non-DL mendekati DL**
- Fakta: jalur Non-DL (Hist + HOG + Random Forest) memperoleh MAE **0,2823 ± 0,0026** dengan latensi **86,35 ± 0,84 ms**, mendekati Transfer Learning ResNet18 (**0,2799 ± 0,0383**) dan mengungguli Autoencoder (**0,3030 ± 0,0062**) maupun Transformer (**0,3938 ± 0,0106**), serta terpaut **0,0478** dari DL terbaik (CNN `0,2345 ± 0,0068`)[cite: 1].
- Dugaan: pada dataset berukuran kecil dengan latar kertas meja yang relatif seragam, fitur ekstraksi manual berbasis gradien (HOG) dan distribusi warna (Histogram) cukup stabil (simpangan baku antar-seed sangat kecil: `0,0026`) dan tidak mudah mengalami *overfitting* dibandingkan model jaringan saraf dalam, meskipun ekstraksi fitur manualnya memiliki latensi inferensi lebih tinggi (86,35 ms dibanding CNN 8,17 ms)[cite: 1].

## Rekomendasi jalur purwarupa (B-min)

- **Jalur:** **CNN** (loss L1, resolusi 224 px)
- **MAE per kelas:** **0,2345 ± 0,0068**[cite: 1] · **Latensi:** **8,17 ms/citra** · **Ukuran model:** **1.736 KB (ONNX)**
- **Alasan dipilih:** CNN memberikan MAE validasi terendah (`0,2345 ± 0,0068`) dengan stabilitas antar-seed yang baik (`sb = 0,0068`)[cite: 1], serta memiliki latensi inferensi tercepat (**8,17 ms**, lebih dari 2× lebih cepat dibandingkan Transfer Learning ResNet18 sebesar `19,21 ms` dan >10× lebih cepat dari Non-DL sebesar `86,35 ms`) dengan ukuran berkas ONNX ringkas (**1.736 KB**) sehingga paling layak untuk purwarupa *real-time*.
- **Batas:** ketepatan susunan CNN pada validasi masih **0,0000** (sedangkan RNN mencapai `0,0833 ± 0,1443` dari 4 susunan validasi, yang memiliki varians sangat tinggi sehingga belum bisa dijadikan dasar klaim)[cite: 1]. Selain itu, seluruh model terlatih masih kalah dari baseline *tebak nol* (`0,2190`) secara MAE agregat dan **belum diuji pada 10 susunan uji**[cite: 1].

## Batas berlaku data

- Hanya 16 susunan latih dan 4 susunan validasi (96 citra), sehingga selisih MAE kecil (0,01–0,03) antar model berada dalam rentang variasi seed dan tidak dianggap bermakna secara statistik[cite: 1].
- Distribusi label didominasi nilai nol, menyebabkan baseline *tebak nol* menghasilkan MAE `0,2190` dan sebagian besar nilai $R^2$ validasi bernilai negatif[cite: 1].
- Objek kecil (terutama kunci dengan MAE `0,5173` pada RNN dan `0,4419` pada AE) belum terhitung dengan andal.
- Hasil hanya berlaku untuk kondisi pengambilan data Sprint 1.

## Pembagian kerja

| Nama | NIM | Jalur | Ablation | Bagian laporan yang ditulis |
|---|---|---|---|---|
| Devyna Sonya Palupi Sanjaya | `123450007` | CNN (loss L1, 224 px) | Resolusi (112 vs 224 px), augmentasi, Non-DL vs CNN | Ringkasan, Protokol, Rekomendasi jalur purwarupa (B-min), serta hasil jalur CNN |
| Muhammad Hanif Dzaky | `123450064` | Transformer Encoder | 4 konfigurasi resolusi & augmentasi, jumlah epoch | Analisis data kecil vs arsitektur, Batas berlaku data, serta hasil jalur Transformer |
| Aliya Ammara Ananta | `123450075` | Transfer Learning (ResNet18) & Non-DL (Hist + HOG + RF) | TL: 4 varian resolusi (96 vs 160 px) & aug; Non-DL: 4 kombinasi fitur (F0–F3) | Perbandingan jalur, Analisis Non-DL mendekati DL, serta hasil jalur TL & Non-DL |
| Juesi Apridelia Saragih | `123450085` | RNN (PatchCNN + Bi-LSTM) | Resolusi (96 vs 224 px), strip vs petak 2×2 (Bi-LSTM vs Bi-GRU), loss L1 vs MSE & flip | Analisis objek kecil, metrik ketepatan susunan, serta hasil jalur RNN |
| Malika Azzahra Salsabila | `123450090` | Autoencoder (AE) | Global 2×2 vs Petak 2×2 (R0_A0, R1_A0), augmentasi geser (R1_A1) | Tabel Ablation, tabel MAE objek kecil, serta hasil jalur Autoencoder |
