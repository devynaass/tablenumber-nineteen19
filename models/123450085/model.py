"""models/123450085/model.py

Arsitektur CNN-RNN (Jalur RNN) untuk penghitungan 8 kelas objek meja.
Mendukung mode urutan strip horizontal ('strip') dan petak grid ('petak2x2', 'petak4x4')
serta pilihan sel LSTM atau GRU.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PatchCNN(nn.Module):
    """Ekstraktor fitur visual ringan untuk tiap strip atau petak citra."""

    def __init__(self, in_channels: int = 3, out_features: int = 128, pool_w: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, pool_w)),
            nn.Flatten(),
            nn.Linear(96 * pool_w, out_features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNLSTM(nn.Module):
    """Memecah citra menjadi urutan strip/petak, mengekstrak fitur CNN, lalu memproses dengan LSTM/GRU."""

    def __init__(
        self,
        num_classes: int = 8,
        in_channels: int = 3,
        mode: str = "strip",
        num_strips: int = 8,
        feature_dim: int = 128,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        rnn_type: str = "lstm",
        bidirectional: bool = True,
    ):
        super().__init__()
        if mode not in ("strip", "petak2x2", "petak4x4"):
            raise ValueError(f"mode tidak dikenal: {mode}")
        if rnn_type not in ("lstm", "gru"):
            raise ValueError(f"rnn_type tidak dikenal: {rnn_type}")

        self.mode = mode
        self.num_strips = num_strips
        pool_w = 4 if mode == "strip" else 2
        self.encoder = PatchCNN(
            in_channels=in_channels,
            out_features=feature_dim,
            pool_w=pool_w,
        )

        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
            nn.Softplus(),
        )

    def _pecah_urutan(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        if self.mode == "strip":
            batas = torch.linspace(0, H, steps=self.num_strips + 1, dtype=torch.long)
            potongan = []
            h_target = max(8, H // self.num_strips)
            for i in range(self.num_strips):
                s = x[:, :, batas[i].item():batas[i + 1].item(), :]
                if s.shape[2] != h_target:
                    s = nn.functional.interpolate(s, size=(h_target, W), mode="bilinear", align_corners=False)
                potongan.append(s)
            return torch.stack(potongan, dim=1)  # (B, S, C, h_target, W)

        grid = 2 if self.mode == "petak2x2" else 4
        gh, gw = H // grid, W // grid
        potongan = []
        for r in range(grid):
            for c in range(grid):
                potongan.append(x[:, :, r * gh:(r + 1) * gh, c * gw:(c + 1) * gw])
        return torch.stack(potongan, dim=1)  # (B, grid*grid, C, gh, gw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_img = self._pecah_urutan(x)            # (B, S, C, hp, wp)
        B, S, C, hp, wp = seq_img.shape
        fitur = self.encoder(seq_img.reshape(B * S, C, hp, wp)).reshape(B, S, -1)
        out, _ = self.rnn(fitur)                   # (B, S, out_dim)
        ringkas = out.mean(dim=1)                  # agregasi seluruh urutan
        return self.head(ringkas)