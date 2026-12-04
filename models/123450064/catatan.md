# Catatan model 123450064

## Alasan optimizer

Model menggunakan AdamW dengan learning rate 0.001 dan weight decay 0.0001.

AdamW dipilih karena mendukung optimisasi parameter model berbasis gradient descent dengan pengaturan weight decay secara terpisah. Optimizer dan parameter ini dipertahankan untuk menjaga konsistensi eksperimen.

## Regularisasi

Komponen regularisasi dan pencegahan overfitting yang digunakan:

- Dropout sebesar 0.1 pada arsitektur Transformer.
- Weight decay sebesar 0.0001 melalui AdamW.
- Augmentasi data pada konfigurasi aktif, berupa horizontal flip, translasi melalui affine transform, dan variasi brightness.
- Normalisasi citra menggunakan mean dan standard deviation dari data training.
- Augmentasi hanya diterapkan pada data training, bukan validasi.

Arsitektur menggunakan patch embedding dengan patch size 16, embedding dimension 64, 4 attention heads, 2 encoder layers, dan feed-forward dimension 128.

## Pencarian hyperparameter (tabel)

Eksperimen dilakukan dengan membandingkan resolusi input, augmentasi, dan jumlah epoch. Seluruh ablation menggunakan seed 1.

| Eksperimen | Resolusi | Augmentasi | Epoch | Val RMSE | Val MAE | Val R² |
|---|---:|---|---:|---:|---:|---:|
| R0-A0 | 96 | Mati | 2 | 0.456494 | 0.400463 | -0.219360 |
| R1-A0 | 160 | Mati | 2 | 0.461278 | 0.412901 | -0.245051 |
| R0-A1 | 96 | Aktif | 2 | 0.451105 | 0.400027 | -0.190739 |
| R1-A1 | 160 | Aktif | 2 | 0.511747 | 0.432882 | -0.532404 |
| R0-A1-E5 | 96 | Aktif | 5 | 0.526763 | 0.416584 | -0.623649 |

Parameter lain dipertahankan: AdamW, learning rate 0.001, weight decay 0.0001, dan batch size 32.

Berdasarkan hasil tersebut, konfigurasi resolusi 96 dengan augmentasi aktif menghasilkan RMSE dan MAE agregat terbaik di antara empat ablation. Pada konfigurasi tersebut, pengujian 5 epoch menghasilkan performa validasi yang lebih rendah dibandingkan 2 epoch. Oleh karena itu, 2 epoch dipilih untuk konfigurasi final.

Pencarian ini merupakan pengujian terbatas terhadap resolusi, augmentasi, dan epoch, bukan pencarian menyeluruh seluruh hyperparameter.

## Ablation (>= 2)

Empat kombinasi ablation dilakukan untuk mengamati pengaruh resolusi dan augmentasi.

Keterangan:
- R0: resolusi 96 x 96.
- R1: resolusi 160 x 160.
- A0: augmentasi mati.
- A1: augmentasi aktif.

| Ablation | Val RMSE | Val MAE | Val R² | Exact Match |
|---|---:|---:|---:|---:|
| R0-A0 | 0.456494 | 0.400463 | -0.219360 | 0% |
| R1-A0 | 0.461278 | 0.412901 | -0.245051 | 0% |
| R0-A1 | 0.451105 | 0.400027 | -0.190739 | 0% |
| R1-A1 | 0.511747 | 0.432882 | -0.532404 | 0% |

Seluruh ablation menggunakan seed 1 dan hanya mengevaluasi data validasi.

Pembahasan:
1. R0-A1 memberikan hasil RMSE dan MAE agregat terbaik di antara empat kombinasi.
2. Pada konfigurasi tanpa augmentasi, resolusi 96 menghasilkan MAE lebih rendah daripada resolusi 160.
3. Pada resolusi 160, penggunaan augmentasi menghasilkan performa yang lebih rendah dibandingkan tanpa augmentasi.
4. Pengujian tambahan R0-A1-E5 menunjukkan bahwa penambahan epoch dari 2 menjadi 5 tidak meningkatkan performa validasi.

Hasil menunjukkan bahwa pengaruh augmentasi bergantung pada resolusi input. Belum dapat disimpulkan bahwa augmentasi selalu meningkatkan performa model.

## Hasil 3 seed konfigurasi akhir

Konfigurasi akhir:
- Resolusi input: 96 x 96.
- Augmentasi: aktif.
- Optimizer: AdamW.
- Learning rate: 0.001.
- Weight decay: 0.0001.
- Batch size: 32.
- Epoch: 2.
- Seed: 1, 2, dan 3.

| Metrik | Seed 1 | Seed 2 | Seed 3 | Rata-rata ± SD |
|---|---:|---:|---:|---:|
| Val RMSE | 0.451105 | 0.453011 | 0.476273 | 0.460130 ± 0.014013 |
| Val MAE | 0.400027 | 0.381609 | 0.399754 | 0.393797 ± 0.010556 |
| Val R² | -0.190739 | -0.200826 | -0.327315 | -0.239627 ± 0.076108 |
| Exact Match | 0% | 0% | 0% | 0% |

Standar deviasi dihitung menggunakan sample standard deviation (ddof=1).

Seluruh eksperimen final menggunakan data_hash yang sama:
366c08fe1dd6031eb728073288512de8

Nilai n_test pada ketiga hasil final adalah 0. Dengan demikian, evaluasi pada Sprint 2 hanya menggunakan data training dan validasi, tanpa menjalankan evaluasi test.

Kesimpulan:
Konfigurasi resolusi 96 dengan augmentasi aktif dipilih berdasarkan hasil perbandingan ablation dan pengujian epoch. Hasil tiga seed menunjukkan variasi performa yang relatif terbatas pada RMSE dan MAE. Namun, seluruh nilai R² masih negatif dan exact match sebesar 0%, sehingga kemampuan prediksi model masih perlu ditingkatkan. Hasil ini menjadi catatan untuk pengembangan berikutnya.
