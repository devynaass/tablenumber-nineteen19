"""models/123450085/run.py  -  CNN-RNN (Jalur RNN), Sprint 2.

    python models/123450085/run.py --seed 1
    python models/123450085/run.py --seed 1 --final   # HANYA sprint akhir (jangan di Sprint 2)
"""
from __future__ import annotations

import argparse
import copy
import csv
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AKAR = Path(__file__).resolve().parents[2]
FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(FOLDER))

from model import CNNLSTM  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402

NIM = "123450085"
JALUR = "rnn"
N_KELAS = 8


def atur_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ke_nchw_float01(X: np.ndarray, ukuran: int) -> torch.Tensor:
    """Pastikan tensor [N, C, ukuran, ukuran] bertipe float32 pada rentang 0..1."""
    t = torch.as_tensor(np.asarray(X, dtype=np.float32))
    if t.ndim == 3:
        t = t.unsqueeze(1)
    elif t.ndim == 4 and t.shape[-1] in (1, 3) and t.shape[1] not in (1, 3):
        t = t.permute(0, 3, 1, 2)
    if t.max() > 1.5:
        t = t / 255.0
    if t.shape[-2] != ukuran or t.shape[-1] != ukuran:
        t = F.interpolate(t, size=(ukuran, ukuran), mode="bilinear", align_corners=False)
    return t.contiguous()


def augmentasi_batch(xb: torch.Tensor, gen: torch.Generator, geser: int, flip: bool) -> torch.Tensor:
    """Augmentasi hanya untuk data latih (skala 0..1): kecerahan/kontras, geser, opsional flip."""
    B, _, H, W = xb.shape
    kontras = torch.empty((B, 1, 1, 1)).uniform_(0.75, 1.25, generator=gen)
    terang = torch.empty((B, 1, 1, 1)).uniform_(-0.10, 0.10, generator=gen)
    xb = (xb * kontras + terang).clamp(0.0, 1.0)

    if geser > 0:
        xp = F.pad(xb, (geser, geser, geser, geser), mode="replicate")
        dx = torch.randint(0, 2 * geser + 1, (B,), generator=gen)
        dy = torch.randint(0, 2 * geser + 1, (B,), generator=gen)
        xb = torch.stack([xp[i, :, dy[i]:dy[i] + H, dx[i]:dx[i] + W] for i in range(B)])

    if flip:
        mask = torch.rand((B,), generator=gen) < 0.5
        if mask.any():
            xb = xb.clone()
            xb[mask] = torch.flip(xb[mask], dims=[3])
    return xb


@torch.no_grad()
def prediksi(
    model: nn.Module,
    X_t: torch.Tensor,
    rerata: torch.Tensor,
    simpangan: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    hasil = []
    for i in range(0, len(X_t), batch_size):
        xb = ((X_t[i:i + batch_size] - rerata) / simpangan).to(device)
        out = model(xb).cpu().numpy()
        hasil.append(out)
    return np.clip(np.concatenate(hasil, axis=0), 0.0, None).astype(np.float32)


def hitung_metrik(y_benar: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
    e = y_pred.astype(np.float64) - y_benar.astype(np.float64)
    mae_kelas = np.abs(e).mean(axis=0)
    mae = float(np.abs(e).mean())
    rmse = float(np.sqrt((e ** 2).mean()))
    ss_tot = float(((y_benar - y_benar.mean()) ** 2).sum())
    r2 = float(1.0 - (e ** 2).sum() / ss_tot) if ss_tot > 0 else 0.0
    bulat = np.clip(np.rint(y_pred), 0, None)
    tepat = float((bulat == y_benar).all(axis=1).mean())
    return mae_kelas, mae, rmse, r2, tepat


def catat_riwayat(
    a: argparse.Namespace,
    kelas: list[str],
    epoch_terbaik: int,
    mae_kelas: np.ndarray,
    mae: float,
    rmse: float,
    r2: float,
    tepat: float,
    durasi: float,
    perangkat: str,
) -> None:
    berkas = FOLDER / "riwayat_latih.csv"
    baris = {
        "waktu": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": a.seed,
        "ukuran": a.ukuran,
        "mode": a.mode,
        "rnn_type": a.rnn_type,
        "hidden_dim": a.hidden_dim,
        "loss": a.loss,
        "aug": not a.tanpa_aug,
        "flip": a.flip and (not a.tanpa_aug),
        "lr": a.lr,
        "wd": a.wd,
        "dropout": a.dropout,
        "epoch_maks": a.epochs,
        "epoch_terbaik": epoch_terbaik,
        "val_mae": round(mae, 4),
        "val_rmse": round(rmse, 4),
        "val_r2": round(r2, 4),
        "ketepatan_susunan": round(tepat, 4),
        **{f"mae_{k.replace(' ', '_')}": round(float(v), 4) for k, v in zip(kelas, mae_kelas)},
        "durasi_detik": round(durasi, 1),
        "perangkat": perangkat,
    }
    baru = not berkas.exists()
    with berkas.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(baris))
        if baru:
            w.writeheader()
        w.writerow(baris)


def main() -> None:
    ap = argparse.ArgumentParser(description="CNN-RNN Jalur RNN - Sprint 2")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--final", action="store_true", help="HANYA sprint akhir: evaluasi data uji")
    ap.add_argument("--ukuran", type=int, default=224, help="Resolusi input (mis. 96, 160, 224)")
    ap.add_argument("--mode", choices=["strip", "petak2x2", "petak4x4"], default="strip")
    ap.add_argument("--num-strips", type=int, default=8)
    ap.add_argument("--rnn-type", choices=["lstm", "gru"], default="lstm")
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--loss", choices=["l1", "smooth_l1", "mse"], default="l1")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--tanpa-aug", action="store_true")
    ap.add_argument("--geser", type=int, default=8)
    ap.add_argument("--flip", action="store_true", help="Uji flip horizontal pada augmentasi")
    ap.add_argument("--sabar", type=int, default=15, help="Early stopping patience")
    ap.add_argument("--maks-menit", type=float, default=18.0)
    ap.add_argument("--perangkat", default=None)
    a = ap.parse_args()

    atur_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perangkat = a.perangkat or (f"cuda {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "cpu laptop")

    print("=" * 64)
    print(f"CNN-{a.rnn_type.upper()} (RNN) | seed={a.seed} | {a.ukuran}px | {a.mode} | loss={a.loss} | aug={not a.tanpa_aug}")
    print("=" * 64)

    X_tr_raw, y_tr_raw, X_va_raw, y_va_raw, X_te_raw, _ = protokol_data.muat()
    X_tr_t = ke_nchw_float01(X_tr_raw, a.ukuran)
    X_va_t = ke_nchw_float01(X_va_raw, a.ukuran)
    X_te_t = ke_nchw_float01(X_te_raw, a.ukuran) if (a.final and X_te_raw is not None) else None

    y_tr = np.asarray(y_tr_raw, dtype=np.float32)
    y_va = np.asarray(y_va_raw, dtype=np.float32)
    y_tr_t = torch.from_numpy(y_tr)

    # Normalisasi per kanal dihitung HANYA dari data latih
    rerata = X_tr_t.mean(dim=(0, 2, 3), keepdim=True)
    simpangan = X_tr_t.std(dim=(0, 2, 3), keepdim=True) + 1e-6

    model = CNNLSTM(
        num_classes=N_KELAS,
        in_channels=X_tr_t.shape[1],
        mode=a.mode,
        num_strips=a.num_strips,
        feature_dim=128,
        hidden_dim=a.hidden_dim,
        dropout=a.dropout,
        rnn_type=a.rnn_type,
        bidirectional=True,
    ).to(device)

    if a.loss == "l1":
        crit = nn.L1Loss()
    elif a.loss == "smooth_l1":
        crit = nn.SmoothL1Loss()
    else:
        crit = nn.MSELoss()

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    gen = torch.Generator().manual_seed(a.seed)
    geser_skala = max(1, round(a.geser * a.ukuran / 224)) if a.geser > 0 else 0

    mae_terbaik = float("inf")
    bobot_terbaik = copy.deepcopy(model.state_dict())
    epoch_terbaik = 0
    sabar = 0

    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        urut = torch.randperm(len(X_tr_t), generator=gen)
        total_loss = 0.0
        for i in range(0, len(urut), a.batch_size):
            idx = urut[i:i + a.batch_size]
            xb = X_tr_t[idx] if a.tanpa_aug else augmentasi_batch(X_tr_t[idx], gen, geser_skala, a.flip)
            xb = ((xb - rerata) / simpangan).to(device)
            yb = y_tr_t[idx].to(device)

            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)

        sched.step()
        p_va_ep = prediksi(model, X_va_t, rerata, simpangan, device)
        val_mae_ep = float(np.abs(p_va_ep - y_va).mean())
        print(f"epoch {ep:3d}/{a.epochs} | train_loss {total_loss / len(X_tr_t):.4f} | val_mae {val_mae_ep:.4f} | {time.time() - t0:.1f}s", flush=True)

        if val_mae_ep < mae_terbaik:
            mae_terbaik = val_mae_ep
            bobot_terbaik = copy.deepcopy(model.state_dict())
            epoch_terbaik = ep
            sabar = 0
        else:
            sabar += 1

        if sabar >= a.sabar:
            print(f"[early stop] {a.sabar} epoch tanpa perbaikan val_mae.")
            break
        if (time.time() - t0) > a.maks_menit * 60:
            print(f"[timeout] batas waktu {a.maks_menit} menit tercapai.")
            break

    durasi = time.time() - t0
    model.load_state_dict(bobot_terbaik)
    torch.save(model.state_dict(), FOLDER / f"rnn_seed{a.seed}.pt")

    p_val = prediksi(model, X_va_t, rerata, simpangan, device)
    p_test = prediksi(model, X_te_t, rerata, simpangan, device) if X_te_t is not None else None

    kelas = list(getattr(protokol_data, "KELAS_OBJEK", [f"k{i}" for i in range(N_KELAS)]))
    mae_kelas, mae, rmse, r2, tepat = hitung_metrik(y_va, p_val)

    print("\nMAE validasi per kelas:")
    for nama, nilai in zip(kelas, mae_kelas):
        print(f"  {nama:14s}: {nilai:.4f}")
    print(f"val_mae: {mae:.4f} | val_rmse: {rmse:.4f} | val_r2: {r2:.4f} | ketepatan_susunan: {tepat:.4f} | epoch_terbaik: {epoch_terbaik}")

    catat_riwayat(a, kelas, epoch_terbaik, mae_kelas, mae, rmse, r2, tepat, durasi, perangkat)

    out_dir = AKAR / "results" / NIM
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_val_path = out_dir / "pred_val.npy"
    np.save(pred_val_path, p_val)

    cmd = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(a.seed),
        "--pred-val", str(pred_val_path),
        "--durasi", f"{durasi:.1f}",
        "--perangkat", perangkat,
    ]
    if p_test is not None:
        pred_test_path = out_dir / "pred_test.npy"
        np.save(pred_test_path, p_test)
        cmd += ["--pred-test", str(pred_test_path)]

    subprocess.run(cmd, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()