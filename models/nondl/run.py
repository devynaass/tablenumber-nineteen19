"""Pembanding non-DL Tim 19: histogram warna + HOG + Random Forest (regresi 8 jumlah objek).

    python models/nondl/run.py --seed 1 [--final]

Fitur dihitung dari citra 224x224 hasil data.muat() (crop A3 yang sama dengan jalur DL):
  - histogram warna: 16 bin per kanal RGB, dinormalisasi (48 angka)
  - HOG pada citra abu-abu yang diperkecil ke 112x112 (orientasi 9, sel 16x16, blok 2x2)
Model: RandomForestRegressor multi-keluaran (random_state = seed).
Setelah melatih, model disimpan ke models/nondl/rf_seed<seed>.joblib dan latensi satu citra
(ekstraksi fitur + prediksi) ditulis ke results/nondl/latensi.json (dibaca alat/komparasi.py).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

FOLDER = Path(__file__).resolve().parent
AKAR = FOLDER.parents[1]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = FOLDER.name
JALUR = "nondl"


def fitur(X: np.ndarray) -> np.ndarray:
    from skimage.feature import hog
    from skimage.transform import resize

    X = np.asarray(X, dtype=np.float32)
    if X.shape[1] == 3:
        X = X.transpose(0, 2, 3, 1)  # -> [N, H, W, C]
    hasil = []
    for img in X:
        hist = np.concatenate([np.histogram(img[..., c], bins=16, range=(0, 1))[0] for c in range(3)]).astype(np.float32)
        hist /= hist.sum() + 1e-6
        abu = resize(img.mean(axis=2), (112, 112), anti_aliasing=True)
        h = hog(abu, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
        hasil.append(np.concatenate([hist, h.astype(np.float32)]))
    return np.stack(hasil)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--pohon", type=int, default=300)
    a = ap.parse_args()

    import joblib
    from sklearn.ensemble import RandomForestRegressor

    t0 = time.time()
    Xtr, ytr, Xva, _, Xte, _ = data.muat()
    Ftr, Fva = fitur(Xtr), fitur(Xva)
    print(f"[nondl] fitur latih {Ftr.shape}, val {Fva.shape}", flush=True)
    rf = RandomForestRegressor(n_estimators=a.pohon, min_samples_leaf=2, random_state=a.seed, n_jobs=-1)
    rf.fit(Ftr, np.asarray(ytr, np.float32))
    pred_val = rf.predict(Fva).astype(np.float32)
    pred_test = rf.predict(fitur(Xte)).astype(np.float32) if a.final and Xte is not None else None
    durasi = time.time() - t0

    path_model = FOLDER / f"rf_seed{a.seed}.joblib"
    joblib.dump(rf, path_model)

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    # latensi satu citra: ekstraksi fitur + prediksi (bukan ONNX)
    sys.path.insert(0, str(AKAR / "alat"))
    from onnx_ukur import ukur_python  # noqa: E402

    lat = ukur_python(lambda x: rf.predict(fitur(x)), [path_model], n=30)
    (out / "latensi.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")
    print(f"[nondl] model {lat['ukuran_kb']} KB, latensi {lat['latensi_ms_median']} ms (bukan ONNX)")

    np.save(out / "pred_val.npy", pred_val)
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(out / "pred_test.npy", pred_test)
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
