"""Pembanding non-DL Tim 19: Ablation fitur & 3-seed Random Forest Regressor (Sprint 2).

    python models/nondl/run.py --seed 1 [--final]
    python models/nondl/run.py --mode sprint2
"""
from __future__ import annotations

import argparse
import json
import shutil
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


def _rgb_ke_hsv(img: np.ndarray) -> np.ndarray:
    """Konversi citra RGB [H, W, 3] skala 0..1 ke HSV [H, W, 3] skala 0..1 secara vektor."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    maxc = np.max(img, axis=-1)
    minc = np.min(img, axis=-1)
    v = maxc
    deltac = maxc - minc
    s = np.where(maxc > 1e-6, deltac / (maxc + 1e-6), 0.0)

    rc = np.where(deltac > 1e-6, (maxc - r) / (deltac + 1e-6), 0.0)
    gc = np.where(deltac > 1e-6, (maxc - g) / (deltac + 1e-6), 0.0)
    bc = np.where(deltac > 1e-6, (maxc - b) / (deltac + 1e-6), 0.0)

    h = np.zeros_like(maxc)
    h = np.where((maxc == r) & (deltac > 1e-6), bc - gc, h)
    h = np.where((maxc == g) & (deltac > 1e-6), 2.0 + rc - bc, h)
    h = np.where((maxc == b) & (deltac > 1e-6), 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    return np.stack([h, s, v], axis=-1).astype(np.float32)


def ekstrak_fitur_varian(X: np.ndarray, varian_fitur: str = "F2_hist_hog") -> np.ndarray:
    """Ekstraksi fitur non-DL sesuai varian ablation."""
    from skimage.feature import hog
    from skimage.filters import sobel
    from skimage.transform import resize

    X = np.asarray(X, dtype=np.float32)
    if X.ndim == 4 and X.shape[1] == 3:
        X = X.transpose(0, 2, 3, 1)  # -> [N, H, W, C]

    hasil = []
    for img in X:
        img = np.clip(img, 0.0, 1.0)
        komponen = []

        if varian_fitur in {"F0_hist_only", "F2_hist_hog", "F3_hist_hsv_hog_edge"}:
            hist_rgb = np.concatenate(
                [np.histogram(img[..., c], bins=16, range=(0, 1))[0] for c in range(3)]
            ).astype(np.float32)
            hist_rgb /= hist_rgb.sum() + 1e-6
            komponen.append(hist_rgb)

        if varian_fitur == "F3_hist_hsv_hog_edge":
            hsv = _rgb_ke_hsv(img)
            hist_hsv = np.concatenate(
                [np.histogram(hsv[..., c], bins=16, range=(0, 1))[0] for c in range(3)]
            ).astype(np.float32)
            hist_hsv /= hist_hsv.sum() + 1e-6
            komponen.append(hist_hsv)

        if varian_fitur in {"F1_hog_only", "F2_hist_hog", "F3_hist_hsv_hog_edge"}:
            abu = resize(img.mean(axis=2), (112, 112), anti_aliasing=True)
            h = hog(
                abu,
                orientations=9,
                pixels_per_cell=(16, 16),
                cells_per_block=(2, 2),
                feature_vector=True,
            ).astype(np.float32)
            komponen.append(h)

        if varian_fitur == "F3_hist_hsv_hog_edge":
            abu = resize(img.mean(axis=2), (112, 112), anti_aliasing=True)
            tepi = sobel(abu)
            # Statistik energi tepi pada grid 4x4 (mendeteksi kerapatan objek kecil di tiap zona meja)
            grid_tepi = []
            for r in range(4):
                for c in range(4):
                    patch = tepi[r * 28 : (r + 1) * 28, c * 28 : (c + 1) * 28]
                    grid_tepi.extend([float(patch.mean()), float(patch.std())])
            komponen.append(np.array(grid_tepi, dtype=np.float32))

        hasil.append(np.concatenate(komponen))
    return np.stack(hasil)


def fitur(X: np.ndarray) -> np.ndarray:
    """Wrapper kompatibel untuk alat ukur latensi standar."""
    return ekstrak_fitur_varian(X, "F2_hist_hog")


def jalankan_satu_eksperimen(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    varian_fitur: str,
    seed: int,
    pohon: int = 300,
    perangkat: str = "cpu laptop",
    simpan_resmi: bool = False,
) -> dict:
    import joblib
    from sklearn.ensemble import RandomForestRegressor

    t0 = time.time()
    Ftr = ekstrak_fitur_varian(Xtr, varian_fitur)
    Fva = ekstrak_fitur_varian(Xva, varian_fitur)
    rf = RandomForestRegressor(n_estimators=pohon, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    rf.fit(Ftr, np.asarray(ytr, np.float32))
    pred_val = rf.predict(Fva).astype(np.float32)
    durasi = time.time() - t0

    y_true = np.asarray(yva, dtype=np.float64)
    err = y_true - pred_val
    val_mae = float(np.abs(err).mean())
    val_rmse = float(np.sqrt((err ** 2).mean()))
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    val_r2 = float(1.0 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else 0.0
    exact_match = float(np.mean(np.all(np.round(pred_val) == y_true, axis=1)))
    mae_kelas = {
        kelas: round(float(np.abs(y_true[:, idx] - pred_val[:, idx]).mean()), 4)
        for idx, kelas in enumerate(data.KELAS_OBJEK)
    }

    # Ukur latensi inferensi 1 citra (ekstraksi fitur + prediksi RF)
    sample_x = Xva[:1]
    for _ in range(3):
        _ = rf.predict(ekstrak_fitur_varian(sample_x, varian_fitur))
    t_lat = []
    for _ in range(25):
        ts = time.perf_counter()
        _ = rf.predict(ekstrak_fitur_varian(sample_x, varian_fitur))
        t_lat.append((time.perf_counter() - ts) * 1000.0)
    latensi_ms = float(np.median(t_lat))

    if simpan_resmi:
        path_model = FOLDER / f"rf_seed{seed}.joblib"
        joblib.dump(rf, path_model)

        out_nondl = AKAR / "results" / "nondl"
        out_nondl.mkdir(parents=True, exist_ok=True)
        np.save(out_nondl / "pred_val.npy", pred_val)

        sys.path.insert(0, str(AKAR / "alat"))
        from onnx_ukur import ukur_python  # noqa: E402

        lat = ukur_python(lambda x: rf.predict(ekstrak_fitur_varian(x, varian_fitur)), [path_model], n=30)
        (out_nondl / "latensi.json").write_text(json.dumps(lat, indent=2), encoding="utf-8")

        # Evaluasi resmi untuk results/nondl/metrics.json (tanpa --pred-test!)
        subprocess.run(
            [
                sys.executable, "-m", "src.common.evaluate",
                "--nim", "nondl",
                "--model", "nondl",
                "--seed", str(seed),
                "--pred-val", str(out_nondl / "pred_val.npy"),
                "--durasi", f"{durasi:.1f}",
                "--perangkat", perangkat,
            ],
            check=True,
            cwd=AKAR,
        )

        # Evaluasi resmi untuk results/baseline/metrics.json agar konsisten di papan tim
        out_base = AKAR / "results" / "baseline"
        out_base.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_nondl / "pred_val.npy", out_base / "pred_val.npy")
        subprocess.run(
            [
                sys.executable, "-m", "src.common.evaluate",
                "--nim", "baseline",
                "--model", "baseline",
                "--seed", str(seed),
                "--pred-val", str(out_base / "pred_val.npy"),
                "--durasi", f"{durasi:.1f}",
                "--perangkat", perangkat,
            ],
            check=True,
            cwd=AKAR,
        )

    return {
        "varian_fitur": varian_fitur,
        "dimensi_fitur": int(Ftr.shape[1]),
        "seed": seed,
        "val_rmse": round(val_rmse, 6),
        "val_mae": round(val_mae, 6),
        "val_r2": round(val_r2, 6),
        "exact_match": round(exact_match, 6),
        "mae_per_kelas": mae_kelas,
        "durasi_detik": round(durasi, 2),
        "latensi_ms_per_img": round(latensi_ms, 3),
        "perangkat": perangkat,
    }


def jalankan_sprint2(pohon: int = 300, perangkat: str = "cpu laptop") -> None:
    print("[1/3] Memuat data primer dari src.protokol.data...")
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    print(f"-> Train: {Xtr.shape}, Val: {Xva.shape}")

    print("\n[2/3] Menjalankan Eksperimen Ablation Fitur Non-DL (Seed 1)...")
    daftar_varian = [
        "F0_hist_only",
        "F1_hog_only",
        "F2_hist_hog",
        "F3_hist_hsv_hog_edge",
    ]
    hasil_ablation = []
    for var in daftar_varian:
        res = jalankan_satu_eksperimen(
            Xtr, ytr, Xva, yva, varian_fitur=var, seed=1, pohon=pohon, perangkat=perangkat, simpan_resmi=False
        )
        hasil_ablation.append(res)
        print(
            f"   -> {var} (dim={res['dimensi_fitur']}): "
            f"Val MAE={res['val_mae']:.4f} | RMSE={res['val_rmse']:.4f} | "
            f"R2={res['val_r2']:.4f} | Exact={res['exact_match']:.4f} | "
            f"Kunci MAE={res['mae_per_kelas']['kunci']:.4f}"
        )

    pemenang = min(hasil_ablation, key=lambda x: x["val_mae"])["varian_fitur"]
    print(f"\n-> Pemenang Ablation Non-DL: {pemenang}")

    print(f"\n[3/3] Menjalankan Konfigurasi Akhir ({pemenang}) pada Seed 1, 2, 3...")
    hasil_3seed = []
    for s in [1, 2, 3]:
        res = jalankan_satu_eksperimen(
            Xtr, ytr, Xva, yva,
            varian_fitur=pemenang,
            seed=s,
            pohon=pohon,
            perangkat=perangkat,
            simpan_resmi=(s == 1),
        )
        hasil_3seed.append(res)
        print(
            f"   -> Seed {s}: Val MAE={res['val_mae']:.4f}, Val RMSE={res['val_rmse']:.4f}, "
            f"Val R2={res['val_r2']:.4f}, Exact={res['exact_match']:.4f}, Latensi={res['latensi_ms_per_img']:.2f} ms/img"
        )

    # Pastikan hasil resmi Seed 1 tetap menjadi acuan di results/nondl & results/baseline
    ringkasan_agg = {}
    for k in ["val_rmse", "val_mae", "val_r2", "exact_match", "durasi_detik", "latensi_ms_per_img"]:
        vals = [h[k] for h in hasil_3seed]
        ringkasan_agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4)}

    mae_kelas_agg = {}
    for kelas in data.KELAS_OBJEK:
        vals = [h["mae_per_kelas"][kelas] for h in hasil_3seed]
        mae_kelas_agg[kelas] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4)}

    ringkasan = {
        "pemenang_ablation": pemenang,
        "ablation_seed1": hasil_ablation,
        "konfigurasi_akhir_3seed": hasil_3seed,
        "ringkasan_3seed_mean_std": ringkasan_agg,
        "mae_per_kelas_3seed_mean_std": mae_kelas_agg,
    }

    for folder_out in [AKAR / "results" / "nondl", AKAR / "results" / "baseline"]:
        folder_out.mkdir(parents=True, exist_ok=True)
        (folder_out / "sprint2_summary.json").write_text(
            json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    print("\n=== SELESAI! Ringkasan tersimpan di results/nondl/sprint2_summary.json & results/baseline/sprint2_summary.json ===")
    print(json.dumps(ringkasan_agg, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "sprint2"], default="single")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--pohon", type=int, default=300)
    a = ap.parse_args()

    if a.mode == "sprint2":
        jalankan_sprint2(pohon=a.pohon, perangkat=a.perangkat)
        return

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
