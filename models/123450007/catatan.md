# Catatan Jalur CNN (NIM 123450007)

Data: `LIPATAN=0`, 16 susunan latih (384 citra) dan 4 susunan validasi (96 citra: S01, S12, S23, S29). Semua angka di catatan ini dari **validasi**, diambil dari `riwayat_latih.csv`, `results/123450007/metrics_seed*.json`, dan `alat/komparasi.py`. `data_hash`: `366c08fe1dd6031eb728073288512de8` (sama untuk ketiga seed).

Catatan data uji: pada 4 Des, 3 seed konfigurasi akhir sempat dijalankan dengan `--final` karena salah instruksi. Konfigurasi sudah dikunci dari validasi sebelum itu, angka uji tidak dipakai untuk memilih atau menyetel model, dan prediksi uji sudah dikeluarkan dari repo. `metrics.json` ditulis ulang dari prediksi validasi yang sama dengan `alat/nilai_ulang_val.py`.

## 1. Arsitektur

CNN kecil dari nol, masukan 3 × 224 × 224, keluaran 8 angka jumlah objek (Softplus, tidak negatif).

| Tahap | Lapisan | Ukuran keluaran |
|---|---|---|
| Stem | Conv 3×3 stride 2, BN, ReLU (32 filter) | 112 × 112 |
| Blok 1 | Conv, BN, ReLU, MaxPool (32) | 56 × 56 |
| Blok 2 | 2 × (Conv, BN, ReLU), MaxPool (64) | 28 × 28 |
| Blok 3 | 2 × (Conv, BN, ReLU), MaxPool (128) | 14 × 14 |
| Kepala | Conv, BN, ReLU, Global Average Pooling, Dropout, Linear 64, ReLU, Linear 8, Softplus | 8 |

Jumlah parameter: 443.944 (`--lebar 32`); 113.976 untuk `--lebar 16`.

## 2. Optimizer dan alasannya

AdamW, lr 1e-3, weight decay 1e-4, jadwal cosine selama 40 epoch, batch 32.

Alasan: laju belajar adaptif per parameter membuat AdamW cepat konvergen tanpa penyetelan lr yang panjang, penting karena anggaran ≤ 20 menit per run di CPU. Weight decay pada AdamW dipisahkan dari gradien sehingga berfungsi sebagai regularisasi yang sebenarnya (berbeda dengan L2 pada Adam biasa). Jadwal cosine menurunkan lr menjelang akhir agar bobot lebih stabil.

## 3. Regularisasi

- Weight decay (AdamW)
- Dropout 0,3 sebelum lapisan linear
- Augmentasi data latih: kontras 0,7–1,3 dan kecerahan ±0,1 (meniru lampu 0 dan 255), geser acak ±8 piksel. Tanpa flip sesuai protokol.
- Berhenti dini: 15 epoch tanpa perbaikan MAE validasi; bobot terbaik dipakai

## 4. Temuan Sprint 1 dan penyempurnaan

| Run | Konfigurasi | val_mae terbaik | Epoch terbaik | Ketepatan susunan | Waktu latih (s) |
|---|---|---|---|---|---|
| 1 | lr 1e-3, lebar 32, dropout 0,3, wd 1e-4, MSE | 0,2772 | 10 | 0 | 764 |
| 2 | lebar 16, dropout 0,5, wd 1e-3, MSE | 0,2848 | 17 | 0 | 351 |
| 3 | lr 3e-4, MSE | 0,3563* | 12 | 0 | 1115 |
| 4 | lr 1e-3, lebar 32, dropout 0,3, wd 1e-4, **L1** | **0,2278** | 21 | 0 | 1087 |

\* Run 3 tidak sah: satu epoch tertahan sekitar 13 menit (laptop tidur atau CPU diperlambat), anggaran 18 menit habis saat MAE validasi masih turun.

Temuan Sprint 1: model cepat menghafal 16 susunan latih (loss latih turun ke 0,03 sementara MAE validasi tertahan). Penyempurnaan untuk Sprint 2: loss diganti L1 (run 4), yang menurunkan MAE validasi dari 0,277 ke 0,228 dan stabil di sepanjang pelatihan. L1 juga mengoptimalkan langsung MAE, metrik utama kasus.

## 5. Ablation Sprint 2 (pilihan pembimbing)

Satu seed (seed 1) per varian.

| Ablation | Varian | MAE val | MAE kunci | MAE spidol | Ketepatan susunan |
|---|---|---|---|---|---|
| 1. Resolusi (utama) | R0: masukan diperkecil ke 112 × 112 (`--resolusi 112`) | 0,247 | 0,529 | 0,281 | 0 |
| | **R1: 224 × 224 (konfigurasi akhir)** | **0,228** | 0,549 | 0,318 | 0 |
| 2. Augmentasi (utama) | A0: tanpa augmentasi (`--tanpa-aug`) | 0,280 | 0,553 | 0,321 | 0 |
| | A1: geser ±8 piksel, kecerahan dan kontras | 0,277 | 0,596 | 0,233 | 0 |
| 5. Non-DL vs CNN | Non-DL: histogram warna + HOG + Random Forest | 0,281 | 0,499 | 0,251 | 0 |
| | **CNN (konfigurasi akhir)** | **0,228** | 0,549 | 0,318 | 0 |
| Tambahan: loss | MSE | 0,277 | 0,596 | 0,233 | 0 |
| | **L1 (konfigurasi akhir)** | **0,228** | 0,549 | 0,318 | 0 |

Kesimpulan:

1. **Resolusi:** 224 menurunkan MAE keseluruhan (0,228 dibanding 0,247), tetapi tidak memperbaiki kunci dan spidol, jadi ukuran citra bukan penghambat utama objek kecil pada data ini.
2. **Augmentasi:** pada 16 susunan latih, augmentasi tidak mengubah MAE keseluruhan secara terukur (0,277 dibanding 0,280), dengan efek per kelas yang bercampur (spidol membaik, kunci memburuk).
3. **Non-DL vs CNN:** CNN lebih baik sekitar 0,05 MAE dan sekitar 11 kali lebih cepat (8 ms dibanding 93 ms), tetapi Non-DL lebih baik pada kunci.
4. **MAE per kelas vs ketepatan susunan:** ketepatan susunan 0 pada semua varian, jadi tidak ada klaim purwarupa akurat hanya dari MAE.

Catatan varian:

- Pilihan pembimbing menyebut R0 = 96 px untuk Sprint 1, tetapi protokol tim sejak Sprint 1 memakai 224 px. Karena itu resolusi dibandingkan dengan memperkecil masukan ke 112 px di dalam model. Resolusi di atas 224 atau petak 2 × 2 butuh crop ulang dari citra mentah di `data.py` yang sudah dibekukan, jadi tidak dijalankan.
- A1 tim tidak memakai balik horizontal karena protokol kasus menghindari augmentasi flip.
- Ablation augmentasi dijalankan pada konfigurasi MSE (Sprint 1); ablation resolusi dan Non-DL vs CNN pada konfigurasi akhir L1.

## 6. Konfigurasi akhir, 3 seed (validasi)

Loss L1, lebar 32, dropout 0,3, AdamW lr 1e-3, weight decay 1e-4, augmentasi A1, resolusi 224.

| Seed | MAE val | Ketepatan susunan val |
|---|---|---|
| 1 | 0,2278 | 0 |
| 2 | 0,2414 | 0 |
| 3 | 0,2342 | 0 |
| Rata-rata ± simpangan | **0,234 ± 0,007** | **0,000 ± 0,000** |

Durasi latih 964 ± 133 detik per seed di CPU laptop.

Patokan validasi: tebak nol 0,219, tebak rata-rata data latih 0,469. CNN belum mengalahkan tebak nol di validasi.

## 7. MAE per kelas (validasi)

| Kelas | CNN (3 seed) | Non-DL (seed 1) | Tebak nol |
|---|---|---|---|
| Botol | 0,146 | 0,192 | 0,000 |
| Gelas | 0,006 | 0,019 | 0,000 |
| Kotak pensil | 0,259 | 0,256 | 0,250 |
| Kunci | 0,590 | 0,499 | 0,500 |
| Spidol | 0,279 | 0,251 | 0,250 |
| Gunting | 0,267 | 0,334 | 0,250 |
| Ponsel | 0,084 | 0,348 | 0,250 |
| Buku | 0,246 | 0,350 | 0,250 |

CNN jelas mengenali ponsel (0,084 dibanding tebak nol 0,250). Kunci adalah kelas tersulit untuk semua model. Validasi tidak memuat botol dan gelas, jadi MAE kedua kelas itu hanya mengukur tebakan palsu.

## 8. Ukuran dan latensi

| Model | Berkas | Ukuran (KB) | Latensi median (ms) |
|---|---|---|---|
| CNN | `models/123450007/model.onnx` | 1736 | 8,17 (p90 12,68) |
| Non-DL | `rf_seed1.joblib` (bukan ONNX) | 1191 | 92,87 |

Diukur di CPU laptop Devyna, satu citra per panggilan. Angka resmi untuk tabel tim diukur di satu laptop yang sama untuk semua jalur (`reports/ukuran_latensi_onnx.md`).

## 9. Keterbatasan

- Data latih hanya 16 susunan; validasi hanya 4 susunan sehingga MAE validasi naik-turun dan simpangan antar seed cukup besar.
- Validasi tidak memuat botol dan gelas.
- Ablation satu seed; selisih kecil antarvarian bisa masih dalam rentang derau.
