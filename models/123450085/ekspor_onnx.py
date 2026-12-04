"""Ekspor CNN-LSTM (models/123450085/rnn_seed<seed>.pt) ke models/123450085/model.onnx.

    python models/123450085/ekspor_onnx.py --seed 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

FOLDER = Path(__file__).resolve().parent
AKAR = FOLDER.parents[1]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(FOLDER))

from alat.onnx_ukur import ekspor, ukur  # noqa: E402
from model import CNNLSTM  # noqa: E402
from run import ke_nchw_float01  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402


class CNNLSTMExport(nn.Module):
    """Wrapper ekuivalen agar ekspor ONNX mendukung batch dinamis dan tanpa AdaptiveAvgPool dinamis."""

    def __init__(self, inti: CNNLSTM):
        super().__init__()
        self.inti = inti

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = x.shape
        z = x.reshape(B, C, 8, 28, 224).permute(0, 2, 1, 3, 4).reshape(B * 8, C, 28, 224)
        for i in range(11):
            z = self.inti.encoder.net[i](z)
        z = z.mean(dim=2).reshape(B * 8, 96, 4, 14).mean(dim=-1).reshape(B * 8, 384)
        for i in range(13, 15):
            z = self.inti.encoder.net[i](z)
        fitur = z.reshape(B, 8, -1)
        n_dir = 2 if self.inti.rnn.bidirectional else 1
        h0 = torch.zeros(n_dir, B, self.inti.rnn.hidden_size, dtype=fitur.dtype, device=fitur.device)
        c0 = torch.zeros_like(h0)
        out, _ = self.inti.rnn(fitur, (h0, c0))
        return self.inti.head(out.mean(dim=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()

    inti = CNNLSTM(
        num_classes=8,
        in_channels=3,
        mode="strip",
        num_strips=8,
        feature_dim=128,
        hidden_dim=64,
        dropout=0.3,
        rnn_type="lstm",
        bidirectional=True,
    )
    inti.load_state_dict(torch.load(FOLDER / f"rnn_seed{a.seed}.pt", map_location="cpu"))
    inti.eval()

    X_tr = ke_nchw_float01(protokol_data.muat()[0], 224)
    rerata = X_tr.mean(dim=(0, 2, 3)).numpy()
    simpangan = (X_tr.std(dim=(0, 2, 3)) + 1e-6).numpy()

    path = ekspor(CNNLSTMExport(inti).eval(), FOLDER / "model.onnx", rerata=rerata, simpangan=simpangan)
    print(ukur(path))


if __name__ == "__main__":
    main()