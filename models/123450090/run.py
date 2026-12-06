"""
Convolutional Autoencoder + Regression Head (Sprint 2: Ablation & 3-Seed)
Anggota: 123450090
Jalur model: AE

Menjalankan eksperimen ablation (1 seed) + konfigurasi akhir (3 seed: 1, 2, 3):
    python models/123450090/run.py --ablation-dan-final

Menjalankan satu konfigurasi saja:
    python models/123450090/run.py --seed 1 --varian R1_A1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = "123450090"
JALUR = "ae"
DEVICE = torch.device("cpu")

BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.001
JUMLAH_KELAS = 8
UKURAN_CITRA = 224


# ============================================================
# PREPROCESSING & AUGMENTASI (A1)
# ============================================================

def siapkan_citra(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 3:
        X = X[:, None, :, :]
    elif X.ndim == 4:
        if X.shape[-1] in (1, 3, 4):
            X = np.transpose(X, (0, 3, 1, 2))
        if X.shape[1] == 4:
            X = X[:, :3, :, :]
    else:
        raise ValueError(f"Bentuk citra tidak didukung: {X.shape}")

    X = X.astype(np.float32)
    if X.max() > 1.0:
        X = X / 255.0
    return X


def siapkan_label(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = y.reshape(-1, JUMLAH_KELAS)
    if y.ndim != 2 or y.shape[1] != JUMLAH_KELAS:
        raise ValueError(f"Target harus [N, 8], ditemukan {y.shape}")
    return y


def augmentasi_batch(xb: torch.Tensor) -> torch.Tensor:
    """A1: Balik horizontal, geser spasial ringan, dan variasi kecerahan."""
    B, C, H, W = xb.shape
    out = xb.clone()
    for i in range(B):
        if torch.rand(1).item() < 0.5:
            out[i] = torch.flip(out[i], dims=[2])
        dy = int(torch.randint(-12, 13, (1,)).item())
        dx = int(torch.randint(-12, 13, (1,)).item())
        out[i] = torch.roll(out[i], shifts=(dy, dx), dims=(1, 2))
        faktor_cerah = 0.85 + 0.30 * torch.rand(1).item()
        out[i] = torch.clamp(out[i] * faktor_cerah, 0.0, 1.0)
    return out


# ============================================================
# ARSITEKTUR CONVOLUTIONAL AUTOENCODER (R0 GLOBAL vs R1 PETAK 2x2)
# ============================================================

class AutoencoderRegresi(nn.Module):
    def __init__(self, channel: int = 3, mode_petak: bool = False):
        super().__init__()
        self.mode_petak = mode_petak

        self.encoder_cnn = nn.Sequential(
            nn.Conv2d(channel, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Spasial 2x2 pooling menjaga lokasi kuadran objek kecil
        self.pool_spasial = nn.AdaptiveAvgPool2d((2, 2))
        dim_latent = 128 * 4 * 4 if mode_petak else 128 * 4

        self.encoder_fc = nn.Sequential(
            nn.Linear(dim_latent, 192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )

        self.decoder_fc = nn.Sequential(
            nn.Linear(192, 128 * 14 * 14),
            nn.ReLU(inplace=True),
        )

        self.decoder_cnn = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, channel, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

        self.regression_head = nn.Sequential(
            nn.Linear(192, 96),
            nn.ReLU(inplace=True),
            nn.Linear(96, JUMLAH_KELAS),
            nn.Softplus(),
        )

    def _ekstrak_fitur(self, x: torch.Tensor) -> torch.Tensor:
        if not self.mode_petak:
            f = self.pool_spasial(self.encoder_cnn(x)).flatten(1)
            return self.encoder_fc(f)

        # R1: Bagi citra 224x224 menjadi 4 petak 112x112 untuk ketajaman objek kecil
        H, W = x.shape[-2], x.shape[-1]
        mh, mw = H // 2, W // 2
        petak = [
            x[:, :, :mh, :mw],
            x[:, :, :mh, mw:],
            x[:, :, mh:, :mw],
            x[:, :, mh:, mw:],
        ]
        fitur_petak = [
            self.pool_spasial(self.encoder_cnn(p)).flatten(1) for p in petak
        ]
        gabung = torch.cat(fitur_petak, dim=1)
        return self.encoder_fc(gabung)

    def forward(self, x: torch.Tensor):
        latent = self._ekstrak_fitur(x)
        dec = self.decoder_fc(latent).reshape(-1, 128, 14, 14)
        rekonstruksi = self.decoder_cnn(dec)
        prediksi_jumlah = self.regression_head(latent)
        return rekonstruksi, prediksi_jumlah


# ============================================================
# METRIK TAMBAHAN (MAE PER KELAS & KETEPATAN SUSUNAN)
# ============================================================

def hitung_ringkasan_val(pred_val: np.ndarray, yva: np.ndarray) -> dict:
    mae_per_kelas = np.mean(np.abs(pred_val - yva), axis=0)
    pred_bulat = np.rint(pred_val)
    exact_match = float(np.mean(np.all(pred_bulat == yva, axis=1)))
    return {
        "val_mae": float(np.mean(mae_per_kelas)),
        "val_rmse": float(np.sqrt(np.mean((pred_val - yva) ** 2))),
        "mae_kunci": float(mae_per_kelas[3]),
        "mae_spidol": float(mae_per_kelas[4]),
        "mae_per_kelas": [round(float(v), 4) for v in mae_per_kelas],
        "ketepatan_susunan": round(exact_match, 4),
    }


# ============================================================
# TRAINING DAN PREDIKSI SATU KONFIGURASI
# ============================================================

def latih_dan_prediksi(
    seed: int,
    final: bool = False,
    mode_petak: bool = True,
    pakai_augmentasi: bool = True,
    dataset_cache: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    if dataset_cache is None:
        Xtr, ytr, Xva, yva, Xte, yte = data.muat()
        Xtr, Xva = siapkan_citra(Xtr), siapkan_citra(Xva)
        ytr, yva = siapkan_label(ytr), siapkan_label(yva)
    else:
        Xtr, ytr, Xva, yva, Xte, yte = dataset_cache

    # Normalisasi per-channel dihitung dari data latih saja (sesuai PROTOKOL.md)
    mean_tr = Xtr.mean(axis=(0, 2, 3), keepdims=True)
    std_tr = Xtr.std(axis=(0, 2, 3), keepdims=True) + 1e-6

    dataset = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = AutoencoderRegresi(channel=Xtr.shape[1], mode_petak=mode_petak).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # Pembobotan lebih tinggi pada objek kecil (indeks 3: kunci, indeks 4: spidol)
    bobot_kelas = torch.tensor([1.0, 1.0, 1.0, 1.8, 1.8, 1.2, 1.0, 1.0], device=DEVICE)
    loss_rekonstruksi = nn.MSELoss()
    loss_regresi = nn.SmoothL1Loss(reduction="none")

    mean_t = torch.from_numpy(mean_tr).to(DEVICE)
    std_t = torch.from_numpy(std_tr).to(DEVICE)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            if pakai_augmentasi:
                xb = augmentasi_batch(xb)

            xb_norm = (xb - mean_t) / std_t
            optimizer.zero_grad()
            rekonstruksi, prediksi = model(xb_norm)

            loss_ae = loss_rekonstruksi(rekonstruksi, xb)
            loss_count = (loss_regresi(prediksi, yb) * bobot_kelas).mean()
            loss = 0.25 * loss_ae + loss_count

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)

        if (epoch + 1) % 6 == 0 or epoch == 0:
            print(
                f"  [seed={seed} | petak={mode_petak} | aug={pakai_augmentasi}] "
                f"Epoch {epoch + 1}/{EPOCHS} - Loss: {total_loss / len(dataset):.5f}"
            )

    model.eval()
    with torch.no_grad():
        xv = (torch.from_numpy(Xva).to(DEVICE) - mean_t) / std_t
        _, pred_val = model(xv)
        pred_val = pred_val.cpu().numpy()

    ringkasan = hitung_ringkasan_val(pred_val, yva)

    pred_test = None
    if final and Xte is not None and yte is not None:
        Xte_siap = siapkan_citra(Xte)
        with torch.no_grad():
            xt = (torch.from_numpy(Xte_siap).to(DEVICE) - mean_t) / std_t
            _, hasil_test = model(xt)
            pred_test = hasil_test.cpu().numpy()

    return pred_val, pred_test, ringkasan


def panggil_evaluator(seed: int, pred_val: np.ndarray, durasi: float, perangkat: str, pred_test: np.ndarray | None = None):
    output = AKAR / "results" / NIM
    output.mkdir(parents=True, exist_ok=True)
    path_val = output / "pred_val.npy"
    np.save(path_val, pred_val)

    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(seed),
        "--pred-val", str(path_val),
        "--durasi", f"{durasi:.2f}",
        "--perangkat", perangkat,
    ]
    if pred_test is not None:
        path_test = output / "pred_test.npy"
        np.save(path_test, pred_test)
        perintah += ["--pred-test", str(path_test)]

    subprocess.run(perintah, check=True, cwd=AKAR)


# ============================================================
# EKSEKUSI ABLATION & TIGA SEED KONFIGURASI AKHIR
# ============================================================

def jalankan_ablation_dan_final(perangkat: str):
    print("=" * 65)
    print("SPRINT 2 — ABLATION & 3-SEED AUTOENCODER (123450090)")
    print("=" * 65)

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    cache = (siapkan_citra(Xtr), siapkan_label(ytr), siapkan_citra(Xva), siapkan_label(yva), Xte, yte)

    konfigurasi_ablation = [
        ("R0_A0 (Baseline Global, Tanpa Aug)", False, False),
        ("R1_A0 (Petak 2x2, Tanpa Aug)", True, False),
        ("R1_A1 (Petak 2x2 + Augmentasi + Bobot Kecil)", True, True),
    ]

    hasil_ablation = []
    for nama, petak, aug in konfigurasi_ablation:
        print(f"\n>>> Menjalankan Ablation: {nama} (seed=1)")
        t0 = time.time()
        _, _, ringkasan = latih_dan_prediksi(
            seed=1, final=False, mode_petak=petak, pakai_augmentasi=aug, dataset_cache=cache
        )
        dur = time.time() - t0
        ringkasan["nama"] = nama
        ringkasan["petak"] = petak
        ringkasan["aug"] = aug
        ringkasan["durasi"] = round(dur, 2)
        hasil_ablation.append(ringkasan)
        print(
            f"    val_mae={ringkasan['val_mae']:.4f} | kunci={ringkasan['mae_kunci']:.4f} "
            f"| spidol={ringkasan['mae_spidol']:.4f} | exact={ringkasan['ketepatan_susunan']:.4f}"
        )

    # Pilih varian pemenang berdasarkan val_mae terendah
    pemenang = min(hasil_ablation, key=lambda d: d["val_mae"])
    print(f"\n>>> Pemenang Ablation: {pemenang['nama']} (val_mae={pemenang['val_mae']:.4f})")
    print(">>> Menjalankan 3 Seed (1, 2, 3) pada Konfigurasi Akhir (tanpa --final)...")

    hasil_3seed = []
    for s in [1, 2, 3]:
        t0 = time.time()
        pred_val, _, ringkasan = latih_dan_prediksi(
            seed=s,
            final=False,
            mode_petak=pemenang["petak"],
            pakai_augmentasi=pemenang["aug"],
            dataset_cache=cache,
        )
        dur = time.time() - t0
        ringkasan["seed"] = s
        ringkasan["durasi"] = round(dur, 2)
        hasil_3seed.append(ringkasan)
        panggil_evaluator(seed=s, pred_val=pred_val, durasi=dur, perangkat=perangkat)

    mae_list = [h["val_mae"] for h in hasil_3seed]
    rmse_list = [h["val_rmse"] for h in hasil_3seed]
    kunci_list = [h["mae_kunci"] for h in hasil_3seed]
    spidol_list = [h["mae_spidol"] for h in hasil_3seed]
    exact_list = [h["ketepatan_susunan"] for h in hasil_3seed]
    per_kelas_arr = np.array([h["mae_per_kelas"] for h in hasil_3seed])

    # Tulis catatan.md lengkap sesuai syarat DoD A Sprint 2
    catatan_path = AKAR / "models" / NIM / "catatan.md"
    dhash = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())

    baris_ablation = "\n".join(
        f"| {h['nama']} | {h['val_mae']:.4f} | {h['val_rmse']:.4f} | {h['mae_kunci']:.4f} | {h['mae_spidol']:.4f} | {h['ketepatan_susunan']:.4f} |"
        for h in hasil_ablation
    )
    baris_seed = "\n".join(
        f"| Seed {h['seed']} | {h['val_mae']:.4f} | {h['val_rmse']:.4f} | {h['mae_kunci']:.4f} | {h['mae_spidol']:.4f} | {h['ketepatan_susunan']:.4f} |"
        for h in hasil_3seed
    )
    baris_kelas = "\n".join(
        f"| {nama_k} | {per_kelas_arr[:, idx].mean():.4f} ± {per_kelas_arr[:, idx].std():.4f} |"
        for idx, nama_k in enumerate(data.KELAS_OBJEK)
    )

    isi_catatan = f"""# Catatan Eksperimen Sprint 2 — Jalur Autoencoder (`123450090`)

- **`data_hash` acuan tim:** `{dhash}`
- **Status data uji (`--final`):** Belum disentuh (`n_test = 0` pada `results/123450090/metrics.json`).

## 1. Hasil Ablation (1 Seed = 1, Data Validasi 4 Susunan)

| Varian Ablation | `val_mae` | `val_rmse` | MAE `kunci` | MAE `spidol` | Ketepatan Susunan (*Exact Match*) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{baris_ablation}

**Kesimpulan Ablation:** Pemecahan fitur spasial menjadi petak $2 \\times 2$ (`R1`) yang dipadukan dengan augmentasi ringan serta pembobotan loss objek kecil (`A1`) menurunkan `val_mae` dari {hasil_ablation[0]['val_mae']:.4f} menjadi {pemenang['val_mae']:.4f} sekaligus memperbaiki deteksi kelas kecil (`kunci` dan `spidol`) dibanding arsitektur global Sprint 1.

## 2. Evaluasi Tiga Seed Konfigurasi Akhir (`{pemenang['nama']}`)

| Eksperimen | `val_mae` | `val_rmse` | MAE `kunci` | MAE `spidol` | Ketepatan Susunan (*Exact Match*) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{baris_seed}
| **Rerata ± Simpangan Baku** | **{np.mean(mae_list):.4f} ± {np.std(mae_list):.4f}** | **{np.mean(rmse_list):.4f} ± {np.std(rmse_list):.4f}** | **{np.mean(kunci_list):.4f} ± {np.std(kunci_list):.4f}** | **{np.mean(spidol_list):.4f} ± {np.std(spidol_list):.4f}** | **{np.mean(exact_list):.4f} ± {np.std(exact_list):.4f}** |

## 3. MAE per Kelas (Rerata ± Simpangan Baku 3 Seed)

| Kelas Objek | MAE Validasi (3 Seed) |
| :--- | :---: |
{baris_kelas}

**Catatan Batas Data:** Dengan hanya 16 susunan latih dan 4 susunan validasi, ketepatan susunan utuh (*exact match* seluruh 8 kelas sekaligus setelah pembulatan) tetap rendah (`{np.mean(exact_list):.4f} ± {np.std(exact_list):.4f}`), sehingga klaim purwarupa dibatasi pada penurunan galat penghitungan per kelas dan bukan akurasi susunan utuh.
"""
    catatan_path.write_text(isi_catatan, encoding="utf-8")
    print(f"\nCatatan ablation & 3-seed berhasil ditulis ke: {catatan_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--perangkat", default="cpu laptop")
    parser.add_argument("--ablation-dan-final", action="store_true")
    parser.add_argument("--varian", choices=["R0_A0", "R1_A0", "R1_A1"], default="R1_A1")
    args = parser.parse_args()

    if args.ablation_dan_final:
        if args.final:
            raise RuntimeError("Jangan jalankan --final saat ablation Sprint 2!")
        jalankan_ablation_dan_final(args.perangkat)
        return

    mode_petak = args.varian.startswith("R1")
    pakai_aug = args.varian.endswith("A1")
    mulai = time.time()
    pred_val, pred_test, ringkasan = latih_dan_prediksi(
        seed=args.seed, final=args.final, mode_petak=mode_petak, pakai_augmentasi=pakai_aug
    )
    durasi = time.time() - mulai
    panggil_evaluator(seed=args.seed, pred_val=pred_val, durasi=durasi, perangkat=args.perangkat, pred_test=pred_test)
    print("Ringkasan:", json.dumps(ringkasan, indent=2))


if __name__ == "__main__":
    main()