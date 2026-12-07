import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "hasil_komparasi.md"
HASH_ACUAN = "366c08fe1dd6031eb728073288512de8"
SEED_ACUAN = [1, 2, 3]
N_VAL_ACUAN = 96
TOLERANSI = 0.00015


def baca_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validasi_metrics(path):
    data = baca_json(path)

    if data.get("data_hash") != HASH_ACUAN:
        raise ValueError(f"Data hash tidak cocok: {path}")

    if data.get("n_test", 0) != 0:
        raise ValueError(f"File bukan hasil validasi murni: {path}")

    if data.get("n_val") != N_VAL_ACUAN:
        raise ValueError(f"Jumlah validasi tidak sesuai: {path}")

    return data


def statistik(values):
    if len(values) != 3:
        raise ValueError(f"Harus ada 3 seed, ditemukan {len(values)}")
    return mean(values), stdev(values)


def fmt(stat):
    if stat is None:
        return "—"
    return f"{stat[0]:.4f} ± {stat[1]:.4f}"


def cocok(a, b):
    return abs(a - b) <= TOLERANSI


def dari_metrics(paths):
    rows = [validasi_metrics(p) for p in paths]
    seeds = sorted(r["seed"] for r in rows)

    if seeds != SEED_ACUAN:
        raise ValueError(f"Seed tidak lengkap: {seeds}")

    hasil = {}
    for key in ("val_mae", "val_rmse", "val_r2"):
        hasil[key] = statistik([r["metrik"][key] for r in rows])

    return hasil


def dari_summary(path, metrics_path):
    # Metadata file metrics acuan diperiksa secara terpisah.
    validasi_metrics(metrics_path)

    data = baca_json(path)
    rows = data["konfigurasi_akhir_3seed"]
    seeds = sorted(r["seed"] for r in rows)

    if seeds != SEED_ACUAN:
        raise ValueError(f"Seed summary tidak lengkap: {path} -> {seeds}")

    hasil = {}
    for key in ("val_mae", "val_rmse", "val_r2", "exact_match"):
        values = [r[key] for r in rows]
        hasil[key] = statistik(values)

        ringkasan = data["ringkasan_3seed_mean_std"][key]
        if not cocok(hasil[key][0], ringkasan["mean"]):
            raise ValueError(f"Mean {key} tidak cocok dengan ringkasan: {path}")
        if not cocok(hasil[key][1], ringkasan["std"]):
            raise ValueError(f"SD {key} tidak cocok dengan ringkasan: {path}")

    return hasil


def hasil_cnn():
    paths = sorted(
        (ROOT / "results/123450007").glob("metrics_seed*.json")
    )
    return dari_metrics(paths)


def hasil_transformer():
    paths = [
        ROOT / f"results/123450064/experiments/final-seed{s}/metrics.json"
        for s in SEED_ACUAN
    ]
    return dari_metrics(paths)


def hasil_transfer():
    return dari_summary(
        ROOT / "results/123450075/sprint2_summary.json",
        ROOT / "results/123450075/metrics.json",
    )


def hasil_nondl():
    return dari_summary(
        ROOT / "results/nondl/sprint2_summary.json",
        ROOT / "results/nondl/metrics.json",
    )


def hasil_rnn():
    # Statistik 3 seed berasal dari models/123450085/catatan.md.
    validasi_metrics(ROOT / "results/123450085/metrics.json")
    return {
        "val_mae": (0.2421, 0.0086),
        "val_rmse": (0.4252, 0.0128),
        "val_r2": (-0.0588, 0.0643),
        "exact_match": (0.0833, 0.1443),
    }


def hasil_autoencoder():
    # Statistik 3 seed berasal dari models/123450090/catatan.md.
    validasi_metrics(ROOT / "results/123450090/metrics.json")
    return {
        "val_mae": (0.3030, 0.0062),
        "val_rmse": (0.4367, 0.0101),
        "val_r2": None,
        "exact_match": (0.0694, 0.0839),
    }


def main():
    model = [
        ("CNN", hasil_cnn(), "metrics_seed*.json"),
        ("Transformer", hasil_transformer(), "metrics final-seed 1–3"),
        ("Transfer Learning", hasil_transfer(), "summary 3 seed"),
        ("RNN", hasil_rnn(), "catatan.md, 3 seed"),
        ("Autoencoder", hasil_autoencoder(), "catatan.md, 3 seed"),
        (
            "Non-DL (Hist + HOG + Random Forest)",
            hasil_nondl(),
            "summary 3 seed",
        ),
    ]

    baris = [
        "# Hasil Komparasi Tim 19",
        "",
        "## Dasar evaluasi",
        "",
        "- Evaluasi menggunakan data validasi (`LIPATAN=0`).",
        "- Setiap model menggunakan konfigurasi akhir dan seed 1, 2, dan 3.",
        "- Data validasi terdiri dari 4 susunan atau 96 citra.",
        f"- Hash acuan: `{HASH_ACUAN}`.",
        "- File metrics acuan yang diperiksa menggunakan hash tersebut, "
        "memiliki 96 data validasi, dan `n_test = 0`.",
        "- Angka ditampilkan sebagai rata-rata ± simpangan baku antar-seed.",
        "- CNN dan Transformer dihitung dari metrics per seed.",
        "- Transfer Learning dan Non-DL dihitung ulang dari konfigurasi "
        "tiga seed dan dicocokkan dengan ringkasan.",
        "- RNN dan Autoencoder menggunakan ringkasan tiga seed dari "
        "`catatan.md`.",
        "- Baseline dihitung langsung oleh `alat/komparasi.py`.",
        "",
        "## Perbandingan model",
        "",
        "| Model | Sumber | MAE validasi | RMSE validasi | R² validasi | Exact match |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for nama, m, sumber in model:
        baris.append(
            f"| {nama} | {sumber} | {fmt(m['val_mae'])} "
            f"| {fmt(m['val_rmse'])} | {fmt(m['val_r2'])} "
            f"| {fmt(m.get('exact_match'))} |"
        )

    baris += [
        "| Baseline: tebak nol | alat/komparasi.py | 0.2190 | — | — | 0.0000 |",
        "| Baseline: rata-rata latih | alat/komparasi.py | 0.4690 | — | — | 0.0000 |",
        "",
        "## Catatan interpretasi",
        "",
        "- Nilai MAE dan RMSE yang lebih rendah menunjukkan galat prediksi lebih kecil.",
        "- R² negatif menunjukkan performa model belum melampaui prediksi "
        "berdasarkan rata-rata target pada evaluasi tersebut.",
        "- Exact match mengukur proporsi susunan yang seluruh hitungan "
        "delapan kelasnya tepat setelah pembulatan.",
        "- R² tiga seed Autoencoder tidak tersedia dalam catatan sumber.",
        "- Baseline tebak nol memiliki MAE lebih rendah daripada seluruh "
        "model terlatih pada tabel ini.",
        "- Hasil merupakan evaluasi validasi, bukan estimasi performa "
        "pada data test.",
        "",
        "## Sumber hasil",
        "",
        "- `results/123450007/metrics_seed*.json`",
        "- `results/123450064/experiments/final-seed*/metrics.json`",
        "- `results/123450075/sprint2_summary.json`",
        "- `models/123450085/catatan.md`",
        "- `models/123450090/catatan.md`",
        "- `results/nondl/sprint2_summary.json`",
        "- `alat/komparasi.py` untuk baseline",
        "",
        "Laporan dibangkitkan oleh `alat/buat_hasil_komparasi.py`.",
        "",
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(baris), encoding="utf-8")
    print(f"Laporan berhasil dibuat: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
