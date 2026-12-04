# Komparasi Tim 19

Data uji `LIPATAN=0`. Angka: rata-rata ± simpangan baku antar seed. Dibangkitkan `alat/komparasi.py`.

| Jalur | Folder | Seed | MAE uji | Ketepatan susunan uji | MAE validasi | ONNX (KB) | Latensi (ms) | Durasi latih (s) |
|---|---|---|---|---|---|---|---|---|
| Patokan: tebak nol | - | - | 0.525 | 0.000 | 0.219 | - | - | - |
| Patokan: tebak rata-rata latih | - | - | 0.559 | 0.000 | 0.469 | - | - | - |
| CNN | 123450007 | 3 | 0.494 ± 0.031 | 0.001 ± 0.002 | 0.234 ± 0.007 | - | - | 964 ± 133 |

## MAE per kelas (uji, rata-rata antar seed)

| Jalur | botol | gelas | kotak pensil | kunci | spidol | gunting | ponsel | buku |
|---|---|---|---|---|---|---|---|---|
| Patokan: tebak nol | 0.498 | 0.602 | 0.402 | 0.303 | 0.900 | 0.598 | 0.398 | 0.498 |
| Patokan: tebak rata-rata latih | 0.500 | 0.525 | 0.451 | 0.500 | 0.699 | 0.600 | 0.600 | 0.600 |
| CNN | 0.597 | 0.563 | 0.406 | 0.376 | 0.797 | 0.593 | 0.301 | 0.319 |

Susunan uji:   
Susunan validasi: 
