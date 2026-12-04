
import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data

NIM = Path(__file__).resolve().parent.name
MODEL = "trf"
JUMLAH_OUTPUT = 8


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PatchTransformer(nn.Module):
    def __init__(self, patch_size=16):
        super().__init__()

        self.patch_size = patch_size

        self.patch_embed = nn.Conv2d(
            3, 64,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Positional embedding dasar 14 x 14.
        # Akan diinterpolasi sesuai resolusi input.
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 196, 64)
        )

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
            activation="gelu"
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.head = nn.Sequential(
            nn.LayerNorm(64),
            nn.Dropout(0.1),
            nn.Linear(64, JUMLAH_OUTPUT)
        )

    def forward(self, x):
        x = self.patch_embed(x)

        tinggi, lebar = x.shape[-2:]

        x = x.flatten(2).transpose(1, 2)

        # Interpolasi positional embedding 2D.
        pos = self.pos_embed.reshape(
            1, 14, 14, 64
        ).permute(0, 3, 1, 2)

        pos = F.interpolate(
            pos,
            size=(tinggi, lebar),
            mode="bicubic",
            align_corners=False
        )

        pos = pos.flatten(2).transpose(1, 2)

        x = x + pos
        x = self.encoder(x)
        x = x.mean(dim=1)

        return self.head(x)


def resize_images(X, resolusi):
    """Resize citra 224 x 224 tanpa mengubah data asli."""
    tensor = torch.from_numpy(
        np.asarray(X, dtype=np.float32)
    )

    return F.interpolate(
        tensor,
        size=(resolusi, resolusi),
        mode="bilinear",
        align_corners=False,
        antialias=True
    )


class DatasetLatih(Dataset):
    def __init__(self, X, y, mean, std, augmentasi=False):
        self.X = X
        self.y = torch.from_numpy(
            np.asarray(y, dtype=np.float32)
        )
        self.mean = mean.squeeze(0)
        self.std = std.squeeze(0)
        self.augmentasi = augmentasi

    def augment(self, x):
        # Horizontal flip.
        if random.random() < 0.5:
            x = torch.flip(x, dims=[2])

        # Pergeseran posisi maksimal sekitar 5%.
        tx = random.uniform(-0.10, 0.10)
        ty = random.uniform(-0.10, 0.10)

        theta = torch.tensor(
            [[
                [1.0, 0.0, tx],
                [0.0, 1.0, ty]
            ]],
            dtype=x.dtype
        )

        grid = F.affine_grid(
            theta,
            size=(1, *x.shape),
            align_corners=False
        )

        x = F.grid_sample(
            x.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False
        ).squeeze(0)

        # Kecerahan ringan.
        brightness = random.uniform(0.9, 1.1)
        x = torch.clamp(x * brightness, 0.0, 1.0)

        return x

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx].clone()

        if self.augmentasi:
            x = self.augment(x)

        x = (x - self.mean) / self.std

        return x, self.y[idx]


def simpan_json(path, isi):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            isi,
            f,
            indent=2,
            ensure_ascii=False
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)

    parser.add_argument(
        "--resolusi",
        type=int,
        choices=[96, 160],
        default=96
    )

    parser.add_argument(
        "--augmentasi",
        choices=["mati", "aktif"],
        default="mati"
    )

    parser.add_argument(
        "--perangkat",
        type=str,
        default="cpu laptop"
    )

    parser.add_argument(
        "--tag",
        type=str,
        default=None
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epoch dan batch size harus positif.")

    if args.tag and (
        Path(args.tag).name != args.tag
        or args.tag in [".", ".."]
    ):
        parser.error("Tag hanya boleh berupa nama folder sederhana.")

    set_seed(args.seed)
    torch.set_num_threads(4)

    device = torch.device("cpu")

    print("=" * 55)
    print("TRANSFORMER SPRINT 2")
    print("=" * 55)

    print("Seed       :", args.seed)
    print("Resolusi   :", args.resolusi)
    print("Augmentasi :", args.augmentasi)
    print("Epoch      :", args.epochs)
    print("Perangkat  :", device)

    # Memuat data menggunakan loader resmi tim.
    print("\nMemuat dataset...")

    X_train, y_train, X_val, y_val, _, _ = data.muat()

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)

    y_train = np.asarray(y_train, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)

    print("Train awal:", X_train.shape, y_train.shape)
    print("Validasi  :", X_val.shape, y_val.shape)

    # Resize dilakukan setelah pemisahan data.
    X_train = resize_images(
        X_train, args.resolusi
    )

    X_val = resize_images(
        X_val, args.resolusi
    )

    # Statistik normalisasi hanya dari training.
    mean = X_train.mean(
        dim=(0, 2, 3),
        keepdim=True
    )

    std = X_train.std(
        dim=(0, 2, 3),
        keepdim=True
    ).clamp_min(1e-6)

    train_dataset = DatasetLatih(
        X_train,
        y_train,
        mean,
        std,
        augmentasi=(args.augmentasi == "aktif")
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    X_val = (
        (X_val - mean) / std
    ).to(dtype=torch.float32)

    y_val_tensor = torch.from_numpy(y_val)

    print("Train setelah resize:", tuple(X_train.shape))
    print("Validasi setelah resize:", tuple(X_val.shape))

    # Inisialisasi model.
    model = PatchTransformer().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    criterion = nn.MSELoss()

    mulai = time.time()

    # Training.
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            pred = model(xb)
            loss = criterion(pred, yb)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)

        rata_loss = total_loss / len(train_dataset)

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"- Train Loss: {rata_loss:.6f}"
        )

    # Evaluasi validasi.
    model.eval()

    with torch.no_grad():
        pred_val = model(X_val).cpu().numpy()

    durasi = time.time() - mulai

    # Metrik per kelas.
    mae_per_kelas = np.mean(
        np.abs(y_val - pred_val),
        axis=0
    )

    pred_bulat = np.rint(
        np.clip(pred_val, 0, None)
    )

    exact_match = np.mean(
        np.all(pred_bulat == y_val, axis=1)
    )

    detail = {
        "mae_per_kelas": {
            nama: float(nilai)
            for nama, nilai in zip(
                data.KELAS_OBJEK,
                mae_per_kelas
            )
        },
        "exact_match_accuracy": float(exact_match),
        "jumlah_data_validasi": int(len(y_val)),
        "seed": args.seed,
        "resolusi": args.resolusi,
        "augmentasi": args.augmentasi,
        "epochs": args.epochs,
        "batch_size": args.batch_size
    }

    # Penamaan eksperimen.
    tag = args.tag or (
        f"R{'0' if args.resolusi == 96 else '1'}-"
        f"A{'1' if args.augmentasi == 'aktif' else '0'}"
    )

    hasil_dir = AKAR / "results" / NIM
    arsip_dir = hasil_dir / "experiments" / tag

    arsip_dir.mkdir(parents=True, exist_ok=True)

    pred_path = arsip_dir / "pred_val.npy"
    np.save(pred_path, pred_val)

    simpan_json(
        arsip_dir / "metrics_detail.json",
        detail
    )

    # Evaluator resmi tim.
    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim", NIM,
        "--model", MODEL,
        "--seed", str(args.seed),
        "--pred-val", str(pred_path),
        "--durasi", str(durasi),
        "--perangkat", args.perangkat
    ]

    print("\nMenjalankan evaluator resmi...")

    subprocess.run(
        perintah,
        cwd=AKAR,
        check=True
    )

    # Arsipkan hasil evaluator agar tidak tertimpa
    # oleh eksperimen berikutnya.
    metrics_resmi = hasil_dir / "metrics.json"

    if not metrics_resmi.exists():
        raise RuntimeError(
            "Evaluator tidak menghasilkan metrics.json"
        )

    shutil.copy2(
        metrics_resmi,
        arsip_dir / "metrics.json"
    )

    print("\n" + "=" * 55)
    print("EKSPERIMEN SELESAI")
    print("=" * 55)

    print("Tag eksperimen :", tag)
    print("MAE per kelas  :", detail["mae_per_kelas"])
    print("Exact match    :", round(exact_match, 4))
    print("Durasi         :", round(durasi, 2), "detik")
    print("Arsip hasil    :", arsip_dir)


if __name__ == "__main__":
    main()
