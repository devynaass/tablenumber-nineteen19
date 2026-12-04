"""Ekspor CNN (bobot cnn_seed<seed>.pt) ke models/123450007/model.onnx lalu ukur ukuran dan latensinya.

    python models/123450007/ekspor_onnx.py --seed 1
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
    ap.add_argument("--lebar", type=int, default=32)   # harus sama dengan saat latih
    a = ap.parse_args()
    import torch

    import run  # run.py CNN di folder ini

    model = run.buat_model(a.lebar, 0.0, 8)
    model.load_state_dict(torch.load(FOLDER / f"cnn_seed{a.seed}.pt", map_location="cpu"))

    # normalisasi sama persis dengan run.py: mean/std per kanal dari data latih
    Xtr = run.ke_nchw(data.muat()[0])
    rerata = Xtr.mean(axis=(0, 2, 3))
    simpangan = Xtr.std(axis=(0, 2, 3)) + 1e-6

    path = ekspor(model, FOLDER / "model.onnx", rerata=rerata, simpangan=simpangan)
    print(ukur(path))


if __name__ == "__main__":
    main()
