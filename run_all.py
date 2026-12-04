"""Satu perintah reproduksi Tim 19.

    python run_all.py --final                 # semua jalur, seed 1 2 3, lalu tabel komparasi
    python run_all.py --seeds 1 --hanya 123450007
    python run_all.py --hanya-tabel           # tanpa melatih, hanya susun ulang tabel dari hasil yang ada

Untuk setiap folder models/<nama>/ yang punya run.py (kecuali TEMPLATE): jalankan run.py per seed,
salin hasilnya ke results/<nama>/{pred_val,pred_test,metrics}_seed<s>.*, lalu panggil
alat/komparasi.py -> reports/komparasi_tim.md.

Catatan: baseline starter (src.common.baseline, ridge pada 150 ribu fitur piksel) sengaja tidak
dijalankan karena butuh memori puluhan GB. Patokan bawah diganti tebak nol dan tebak rata-rata
di alat/komparasi.py.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    subprocess.run(perintah, check=True, cwd=AKAR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true", help="evaluasi data uji (konfigurasi akhir saja)")
    ap.add_argument("--hanya", nargs="*", default=None, help="folder models/ tertentu saja")
    ap.add_argument("--hanya-tabel", action="store_true")
    ap.add_argument("--nama", nargs="*", default=[], help="diteruskan ke alat/komparasi.py, mis. 123450007=CNN")
    a = ap.parse_args()

    if not a.hanya_tabel:
        anggota = sorted(p for p in (AKAR / "models").iterdir() if p.is_dir() and (p / "run.py").exists()
                         and p.name != "TEMPLATE" and (a.hanya is None or p.name in a.hanya))
        for m in anggota:
            hasil = AKAR / "results" / m.name
            for s in a.seeds:
                perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)] + (["--final"] if a.final else [])
                jalankan(perintah)
                for dasar, akhiran in (("pred_val", ".npy"), ("pred_test", ".npy"), ("metrics", ".json")):
                    sumber = hasil / f"{dasar}{akhiran}"
                    if sumber.exists():
                        shutil.copy2(sumber, hasil / f"{dasar}_seed{s}{akhiran}")
    jalankan([sys.executable, str(AKAR / "alat" / "komparasi.py"), *(["--nama", *a.nama] if a.nama else [])])


if __name__ == "__main__":
    main()
