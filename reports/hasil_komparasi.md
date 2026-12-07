# Hasil Komparasi Tim 19

## Dasar evaluasi

- Evaluasi menggunakan data validasi (`LIPATAN=0`).
- Setiap model menggunakan konfigurasi akhir dan seed 1, 2, dan 3.
- Data validasi terdiri dari 4 susunan atau 96 citra.
- Hash acuan: `366c08fe1dd6031eb728073288512de8`.
- File metrics acuan yang diperiksa menggunakan hash tersebut, memiliki 96 data validasi, dan `n_test = 0`.
- Angka ditampilkan sebagai rata-rata ± simpangan baku antar-seed.
- CNN dan Transformer dihitung dari metrics per seed.
- Transfer Learning dan Non-DL dihitung ulang dari konfigurasi tiga seed dan dicocokkan dengan ringkasan.
- RNN dan Autoencoder menggunakan ringkasan tiga seed dari `catatan.md`.
- Baseline dihitung langsung oleh `alat/komparasi.py`.

## Perbandingan model

| Model | Sumber | MAE validasi | RMSE validasi | R² validasi | Exact match |
|---|---|---:|---:|---:|---:|
| CNN | metrics_seed*.json | 0.2345 ± 0.0068 | 0.4502 ± 0.0205 | -0.1878 ± 0.1084 | — |
| Transformer | metrics final-seed 1–3 | 0.3938 ± 0.0106 | 0.4601 ± 0.0140 | -0.2396 ± 0.0761 | — |
| Transfer Learning | summary 3 seed | 0.2799 ± 0.0383 | 0.4061 ± 0.0704 | 0.0158 ± 0.3271 | 0.0243 ± 0.0421 |
| RNN | catatan.md, 3 seed | 0.2421 ± 0.0086 | 0.4252 ± 0.0128 | -0.0588 ± 0.0643 | 0.0833 ± 0.1443 |
| Autoencoder | catatan.md, 3 seed | 0.3030 ± 0.0062 | 0.4367 ± 0.0101 | — | 0.0694 ± 0.0839 |
| Non-DL (Hist + HOG + Random Forest) | summary 3 seed | 0.2823 ± 0.0026 | 0.4296 ± 0.0009 | -0.0798 ± 0.0046 | 0.0000 ± 0.0000 |
| Baseline: tebak nol | alat/komparasi.py | 0.2190 | — | — | 0.0000 |
| Baseline: rata-rata latih | alat/komparasi.py | 0.4690 | — | — | 0.0000 |

## Catatan interpretasi

- Nilai MAE dan RMSE yang lebih rendah menunjukkan galat prediksi lebih kecil.
- R² negatif menunjukkan model memiliki galat lebih besar daripada prediktor konstan yang menggunakan rata-rata label pada data validasi.
- Exact match mengukur proporsi susunan yang seluruh hitungan delapan kelasnya tepat setelah pembulatan.
- R² tiga seed Autoencoder tidak tersedia dalam catatan sumber.
- Baseline tebak nol memiliki MAE lebih rendah daripada seluruh model terlatih pada tabel ini.
- Hasil merupakan evaluasi validasi, bukan estimasi performa pada data test.

## Sumber hasil

- `results/123450007/metrics_seed*.json`
- `results/123450064/experiments/final-seed*/metrics.json`
- `results/123450075/sprint2_summary.json`
- `models/123450085/catatan.md`
- `models/123450090/catatan.md`
- `results/nondl/sprint2_summary.json`
- `alat/komparasi.py` untuk baseline

Laporan dibangkitkan oleh `alat/buat_hasil_komparasi.py`.
