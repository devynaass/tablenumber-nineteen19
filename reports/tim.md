# Laporan Tim 19 · Sprint 2

> Semua angka diambil dari berkas di `results/` hasil `run_all.py --seeds 1 2 3`, ditulis sebagai rerata ± simpangan baku (3 seed). Bagian yang berisi tafsiran diberi label **Dugaan**.

## Ringkasan

- **Kasus:** regresi jumlah 8 kelas objek di area kertas meja.
- **Temuan Sprint 2:** dengan [resolusi ... px / augmentasi posisi] dan 3 seed, MAE per kelas jalur terbaik [x,xx ± x,xx] dibanding penebak [x,xx]. Kunci dan spidol masih [MAE x,xx / sering salah]. Ketepatan susunan [x,xx ± x,xx].

## Protokol

- Split per susunan: 16 susunan latih, 4 susunan validasi, 10 susunan uji.
- Uji 10 susunan **belum dievaluasi**. `--final` tidak dipakai.
- Input: ROI kertas, ukuran [96] px. Keluaran: 8 nilai regresi (jumlah per kelas).
- Metrik utama: MAE per kelas. Pendukung: ketepatan susunan dan MAE per kelas objek. R² [diabaikan karena ...].
- Seed 1, 2, 3.
- Baseline starter dilewati karena [alasan].
- Data Sprint 1 dipakai apa adanya, tanpa pengambilan data ulang.

## Hasil

Sumber angka: `results/[nama_berkas]`

### Perbandingan jalur

| Jalur | MAE per kelas (rerata ± sb) | Ketepatan susunan | Parameter | Latensi (ms) |
|---|---|---|---|---|
| Penebak (rerata data latih) | | | - | - |
| Non-DL ([metode]) | | | | |
| CNN | | | | |
| RNN | | | | |
| TL ([backbone]) | | | | |

### Ablation

| Jalur | Variasi | MAE (rerata ± sb) | Selisih dari konfigurasi dasar |
|---|---|---|---|
| CNN | resolusi 96 px → [...] px | | |
| CNN | + augmentasi posisi | | |
| RNN | resolusi / jumlah petak [...] | | |
| RNN | + augmentasi posisi | | |
| [jalur lain] | [...] | | |

### MAE objek kecil

| Jalur | Kunci | Spidol | Gelas |
|---|---|---|---|
| Penebak | | | |
| CNN | | | |
| RNN | | | |
| Non-DL | | | |

### Pembanding COCO (tanpa pelatihan)

Hanya berlaku untuk 5 dari 8 kelas: bottle, phone, scissors, book, cup.
[Kalau tidak dikerjakan, ganti bagian ini dengan: "Tidak dikerjakan di Sprint 2."]

| Kelas | MAE detektor COCO | MAE jalur terbaik |
|---|---|---|
| bottle | | |
| phone | | |
| scissors | | |
| book | | |
| cup | | |

## Analisis

**Data kecil vs arsitektur**
- Fakta: [contoh: selisih MAE antar jalur DL hanya x,xx, lebih kecil dari sb antar seed x,xx].
- Dugaan: batas utama ada di jumlah data (16 susunan latih), bukan di pilihan arsitektur.

**Objek kecil**
- Fakta: MAE kunci [x,xx] dan spidol [x,xx], lebih tinggi dari kelas lain [x,xx].
- Dugaan: di 96 px objek kecil hanya tersisa beberapa piksel. Hasil ablation resolusi [mendukung / tidak mendukung] dugaan ini.

**Non-DL mendekati DL**
- Fakta: non-DL [x,xx ± x,xx] vs DL terbaik [x,xx ± x,xx].
- Dugaan: [...]

## Rekomendasi jalur purwarupa (B-min)

- **Jalur:** [CNN / RNN / non-DL]
- **MAE per kelas:** [x,xx ± x,xx] · **Latensi:** [... ms] · **Ukuran model:** [... MB / ... parameter]
- **Alasan dipilih:** [contoh: MAE setara jalur lain dalam rentang sb, tapi paling ringan dan paling cepat].
- **Batas:** ketepatan susunan [x,xx] dihitung dari 4 susunan validasi, jadi belum bisa dijadikan dasar klaim. Model belum diuji di 10 susunan uji.

## Batas berlaku data

- Hanya 16 susunan latih dan 4 susunan validasi, jadi selisih MAE kecil (0,01-0,03) tidak dianggap bermakna.
- Objek kecil (kunci, spidol) belum terhitung dengan andal.
- Hasil hanya berlaku untuk kondisi pengambilan data Sprint 1 ([meja, pencahayaan, sudut kamera]).
- [batas lain]

## Pembagian kerja

| Nama | NIM | Jalur | Ablation | Bagian laporan yang ditulis |
|---|---|---|---|---|
| | | | | |
| | | | | |
| | | | | |
| | | | | |
| | | | | |
| | | | | |
