# Komparasi Tim 19

Data validasi `LIPATAN=0`. Angka: rata-rata ± simpangan baku antar seed. Dibangkitkan `alat/komparasi.py`.

| Jalur | Folder | Seed | MAE validasi | Ketepatan susunan validasi | ONNX (KB) | Latensi (ms) | Durasi latih (s) |
|---|---|---|---|---|---|---|---|
| Patokan: tebak nol | - | - | 0.219 | 0.000 | - | - | - |
| Patokan: tebak rata-rata latih | - | - | 0.469 | 0.000 | - | - | - |
| cnn | 123450007 | 3 | 0.234 ± 0.007 | 0.000 ± 0.000 | 1736.0 | 3.6 | 964 ± 133 |

## MAE per kelas (validasi, rata-rata antar seed)

| Jalur | botol | gelas | kotak pensil | kunci | spidol | gunting | ponsel | buku |
|---|---|---|---|---|---|---|---|---|
| Patokan: tebak nol | 0.000 | 0.000 | 0.250 | 0.500 | 0.250 | 0.250 | 0.250 | 0.250 |
| Patokan: tebak rata-rata latih | 0.438 | 0.375 | 0.375 | 0.500 | 0.500 | 0.562 | 0.500 | 0.500 |
| cnn | 0.146 | 0.006 | 0.259 | 0.590 | 0.279 | 0.267 | 0.084 | 0.246 |

Susunan uji:   
Susunan validasi: 
