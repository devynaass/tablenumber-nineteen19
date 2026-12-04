"""CONTOH skrip ekspor ONNX untuk jalur selain CNN. Salin ke models/<nim>/ekspor_onnx.py lalu ubah 3 bagian bertanda UBAH.

    python models/<nim>/ekspor_onnx.py --seed 1

Syarat: run.py menyimpan bobot ke models/<nim>/model_seed<seed>.pt (torch.save(model.state_dict(), ...)).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent
AKAR = FOLDER.parents[1]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(FOLDER))

from alat.onnx_ukur import ekspor, ukur  # noqa: E402
from src.protokol import data  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import torch

    # UBAH 1: buat model PERSIS seperti di run.py kamu (arsitektur dan argumen yang sama)
    import run  # run.py di folder ini
    model = run.buat_model()  # contoh; ganti dengan fungsi/kelas pembuat model di run.py kamu

    # UBAH 2: nama berkas bobot yang disimpan run.py
    model.load_state_dict(torch.load(FOLDER / f"model_seed{a.seed}.pt", map_location="cpu"))

    # UBAH 3: normalisasi PERSIS seperti di run.py. Kalau run.py tidak menormalisasi, isi None.
    Xtr = np.asarray(data.muat()[0], dtype=np.float32)
    rerata = Xtr.mean(axis=(0, 2, 3))
    simpangan = Xtr.std(axis=(0, 2, 3)) + 1e-6

    path = ekspor(model, FOLDER / "model.onnx", rerata=rerata, simpangan=simpangan)
    print(ukur(path))


if __name__ == "__main__":
    main()
