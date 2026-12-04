import sys
import time
import json
import subprocess
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torchvision.models as models

AKAR = Path(__file__).resolve().parents[2]
sys.path.append(str(AKAR))

from src.protokol.data import muat, KELAS_OBJEK


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def siapkan_tensor(X_raw, y_raw=None, img_size: int = 160):
    """Konversi [N, 3, H, W] ke ukuran target (img_size x img_size) + normalisasi ImageNet."""
    X = np.array(X_raw, dtype=np.float32)
    if X.ndim == 4 and X.shape[-1] in [1, 3, 4] and X.shape[1] not in [1, 3, 4]:
        X = np.transpose(X, (0, 3, 1, 2))
    if X.max() > 1.0:
        X = X / 255.0

    X_tensor = torch.tensor(X, dtype=torch.float32)
    if X_tensor.shape[-2:] != (img_size, img_size):
        X_tensor = F.interpolate(
            X_tensor, size=(img_size, img_size), mode="bilinear", align_corners=False
        )

    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    if X_tensor.shape[1] == 3:
        X_tensor = (X_tensor - mean) / std

    if y_raw is not None:
        y_tensor = torch.tensor(np.array(y_raw), dtype=torch.float32)
        return X_tensor, y_tensor
    return X_tensor


def augmentasi_batch(x: torch.Tensor) -> torch.Tensor:
    """Augmentasi A1: balik horizontal, geser ringan, dan kecerahan/kontras ringan."""
    b, c, h, w = x.shape
    out = x.clone()

    # 1. Balik horizontal acak (50%)
    flip_mask = torch.rand(b, device=x.device) < 0.5
    if flip_mask.any():
        out[flip_mask] = torch.flip(out[flip_mask], dims=[3])

    # 2. Geser ringan (maks ±8% ukuran gambar)
    max_shift_y = max(1, int(0.08 * h))
    max_shift_x = max(1, int(0.08 * w))
    for i in range(b):
        dy = random.randint(-max_shift_y, max_shift_y)
        dx = random.randint(-max_shift_x, max_shift_x)
        out[i] = torch.roll(out[i], shifts=(dy, dx), dims=(1, 2))

    # 3. Kecerahan & kontras ringan (±12%)
    scale = 1.0 + (torch.rand((b, 1, 1, 1), device=x.device) * 0.24 - 0.12)
    bias = torch.rand((b, 1, 1, 1), device=x.device) * 0.20 - 0.10
    out = out * scale + bias
    return out


class TransferLearningModel(nn.Module):
    """Model Transfer Learning (ResNet18) untuk regresi jumlah 8 objek meja."""

    def __init__(self, num_outputs=8, unfreeze_layer3: bool = True):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for name, param in self.backbone.named_parameters():
            if "layer4" in name or "fc" in name or (unfreeze_layer3 and "layer3" in name):
                param.requires_grad = True
            else:
                param.requires_grad = False

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(256, num_outputs),
        )

    def forward(self, x):
        return self.backbone(x)


def prediksi_batch(model, X_tensor, device, batch_size=32):
    model.eval()
    loader = DataLoader(TensorDataset(X_tensor), batch_size=batch_size, shuffle=False)
    preds = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            preds.append(model(batch_x).cpu().numpy())
    return np.vstack(preds)


def hitung_metrik_detail(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = np.abs(y_pred - y_true)
    mae_per_kelas = {kelas: round(float(err[:, idx].mean()), 4) for idx, kelas in enumerate(KELAS_OBJEK)}
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    mae = float(np.mean(err))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot) if ss_tot > 0 else 0.0
    exact_match = float(np.mean(np.all(np.rint(y_pred) == np.rint(y_true), axis=1)))
    return {
        "val_rmse": round(rmse, 6),
        "val_mae": round(mae, 6),
        "val_r2": round(r2, 6),
        "exact_match": round(exact_match, 6),
        "mae_per_kelas": mae_per_kelas,
    }


def latih_satu_run(
    X_train_raw,
    y_train_raw,
    X_val_raw,
    y_val_raw,
    seed: int,
    img_size: int,
    use_aug: bool,
    epochs: int,
    lr: float,
):
    mulai_waktu = time.time()
    set_seed(seed)

    X_train, y_train = siapkan_tensor(X_train_raw, y_train_raw, img_size=img_size)
    X_val, _ = siapkan_tensor(X_val_raw, y_val_raw, img_size=img_size)

    num_outputs = y_train.shape[1] if y_train.ndim > 1 else 1
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perangkat_str = "cuda" if torch.cuda.is_available() else "cpu"

    model = TransferLearningModel(num_outputs=num_outputs, unfreeze_layer3=True).to(device)
    criterion = nn.SmoothL1Loss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_mae = float("inf")
    best_weights = None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            if use_aug:
                batch_x = augmentasi_batch(batch_x)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_preds = prediksi_batch(model, X_val, device)
        val_mae = float(np.mean(np.abs(val_preds - y_val_raw)))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_weights is not None:
        model.load_state_dict(best_weights)

    # Ukur latensi inferensi per gambar (ms)
    t_inf0 = time.time()
    pred_val_final = prediksi_batch(model, X_val, device)
    latensi_ms = ((time.time() - t_inf0) / max(1, len(X_val))) * 1000.0

    durasi = round(time.time() - mulai_waktu, 2)
    detail = hitung_metrik_detail(y_val_raw, pred_val_final)
    detail["seed"] = seed
    detail["img_size"] = img_size
    detail["augmentasi"] = use_aug
    detail["durasi_detik"] = durasi
    detail["latensi_ms_per_img"] = round(latensi_ms, 3)
    detail["perangkat"] = perangkat_str
    return pred_val_final, detail


def simpan_metrics_resmi(pred_val: np.ndarray, seed: int, durasi: float, perangkat: str):
    """Panggil src.common.evaluate TANPA --pred-test (aturan Sprint 2)."""
    temp_dir = AKAR / "results" / "123450075"
    temp_dir.mkdir(parents=True, exist_ok=True)
    pred_val_path = temp_dir / "pred_val_tmp.npy"
    np.save(pred_val_path, pred_val)

    cmd = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", "123450075",
        "--model", "transfer_learning_resnet18",
        "--seed", str(seed),
        "--perangkat", perangkat,
        "--durasi", f"{durasi:.2f}",
        "--pred-val", str(pred_val_path),
    ]
    subprocess.run(cmd, check=True)
    if pred_val_path.exists():
        pred_val_path.unlink()


def main():
    parser = argparse.ArgumentParser(description="Sprint 2 TL ResNet18: Ablation & 3-Seed")
    parser.add_argument("--mode", choices=["single", "sprint2"], default="sprint2",
                        help="sprint2 = jalankan ablation + 3 seed konfigurasi akhir")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--aug", action="store_true")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=5e-4)
    args = parser.parse_args()

    print("[1/3] Memuat data primer dari src.protokol.data...")
    X_train_raw, y_train_raw, X_val_raw, y_val_raw, _, _ = muat()
    print(f"-> Train: {X_train_raw.shape}, Val: {X_val_raw.shape}")

    out_dir = AKAR / "results" / "123450075"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "single":
        pred_val, detail = latih_satu_run(
            X_train_raw, y_train_raw, X_val_raw, y_val_raw,
            seed=args.seed, img_size=args.img_size, use_aug=args.aug,
            epochs=args.epochs, lr=args.lr,
        )
        simpan_metrics_resmi(pred_val, args.seed, detail["durasi_detik"], detail["perangkat"])
        print(json.dumps(detail, indent=2))
        return

    # === MODE SPRINT 2: ABLATION (1 SEED) + KONFIGURASI AKHIR (3 SEED) ===
    print("\n[2/3] Menjalankan Eksperimen Ablation Sprint 2 (Seed 1)...")
    varian_ablation = [
        ("R0_A0_96px_noaug", 96, False),
        ("R1_A0_160px_noaug", 160, False),
        ("R0_A1_96px_aug", 96, True),
        ("R1_A1_160px_aug", 160, True),
    ]

    hasil_ablation = []
    for nama, sz, aug in varian_ablation:
        print(f"   -> Menguji varian {nama} (img_size={sz}, aug={aug}, seed=1)...")
        _, detail = latih_satu_run(
            X_train_raw, y_train_raw, X_val_raw, y_val_raw,
            seed=1, img_size=sz, use_aug=aug, epochs=args.epochs, lr=args.lr,
        )
        detail["varian"] = nama
        hasil_ablation.append(detail)
        print(
            f"      Val MAE: {detail['val_mae']:.4f} | RMSE: {detail['val_rmse']:.4f} | "
            f"Exact: {detail['exact_match']:.4f} | Kunci MAE: {detail['mae_per_kelas']['kunci']:.4f} | "
            f"Spidol MAE: {detail['mae_per_kelas']['spidol']:.4f}"
        )

    # Pilih pemenang ablation berdasarkan Val MAE terkecil
    pemenang = min(hasil_ablation, key=lambda d: d["val_mae"])
    best_size = pemenang["img_size"]
    best_aug = pemenang["augmentasi"]
    print(f"\n-> Pemenang Ablation: {pemenang['varian']} (Val MAE = {pemenang['val_mae']:.4f})")

    print(f"\n[3/3] Menjalankan Konfigurasi Akhir ({pemenang['varian']}) pada Seed 1, 2, 3...")
    hasil_3seed = []
    pred_seed1 = None
    detail_seed1 = None

    for s in [1, 2, 3]:
        print(f"   -> Melatih konfigurasi akhir Seed {s}/3...")
        pred_val, detail = latih_satu_run(
            X_train_raw, y_train_raw, X_val_raw, y_val_raw,
            seed=s, img_size=best_size, use_aug=best_aug, epochs=args.epochs, lr=args.lr,
        )
        hasil_3seed.append(detail)
        if s == 1:
            pred_seed1 = pred_val
            detail_seed1 = detail
        print(
            f"      Seed {s}: Val MAE={detail['val_mae']:.4f}, Val RMSE={detail['val_rmse']:.4f}, "
            f"Val R2={detail['val_r2']:.4f}, Exact={detail['exact_match']:.4f}, "
            f"Latensi={detail['latensi_ms_per_img']:.2f} ms/img"
        )

    # Simpan metrics.json resmi dari seed 1 (agar format baku Workbench tetap valid & tanpa test)
    if pred_seed1 is not None and detail_seed1 is not None:
        simpan_metrics_resmi(pred_seed1, 1, detail_seed1["durasi_detik"], detail_seed1["perangkat"])

    # Hitung ringkasan rerata ± simpangan baku untuk 3 seed
    ringkasan = {}
    for k in ["val_rmse", "val_mae", "val_r2", "exact_match", "durasi_detik", "latensi_ms_per_img"]:
        vals = [h[k] for h in hasil_3seed]
        ringkasan[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)), 4),
        }

    mae_kelas_3seed = {}
    for kelas in KELAS_OBJEK:
        vals = [h["mae_per_kelas"][kelas] for h in hasil_3seed]
        mae_kelas_3seed[kelas] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)), 4),
        }

    laporan_json = {
        "pemenang_ablation": pemenang["varian"],
        "ablation_seed1": hasil_ablation,
        "konfigurasi_akhir_3seed": hasil_3seed,
        "ringkasan_3seed_mean_std": ringkasan,
        "mae_per_kelas_3seed_mean_std": mae_kelas_3seed,
    }
    (out_dir / "sprint2_summary.json").write_text(
        json.dumps(laporan_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("\n=== SELESAI! Ringkasan tersimpan di results/123450075/sprint2_summary.json ===")
    print(json.dumps(ringkasan, indent=2))


if __name__ == "__main__":
    main()