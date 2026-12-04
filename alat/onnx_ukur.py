"""Ekspor model ke ONNX lalu ukur ukuran (KB) dan latensi (ms) dengan cara yang sama untuk semua jalur.

Kontrak ONNX tim (supaya purwarupa bisa memakai model jalur mana pun):
    masukan  "citra"  : float32 [N, 3, 224, 224], skala 0..1 (sesudah crop A3 + resize, BELUM dinormalisasi)
    keluaran "jumlah" : float32 [N, 8], urutan kelas = data.KELAS_OBJEK
Normalisasi (mean/std data latih) ikut dimasukkan ke dalam berkas ONNX.

Dari skrip ekspor jalur masing-masing (lihat alat/contoh_ekspor_onnx.py):
    from alat.onnx_ukur import ekspor
    ekspor(model, "models/<nim>/model.onnx", rerata=..., simpangan=...)

Ukur semua model di SATU laptop yang sama (angka latensi baru bisa dibandingkan kalau laptopnya sama):
    python alat/onnx_ukur.py models/*/model.onnx
Hasil: reports/ukuran_latensi_onnx.md dan reports/ukuran_latensi_onnx.json
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[1]


def _bungkus(model, rerata, simpangan):
    import torch
    import torch.nn as nn

    class BungkusNormalisasi(nn.Module):
        def __init__(self, inti, rerata, simpangan):
            super().__init__()
            self.inti = inti
            r = torch.as_tensor(np.asarray(rerata if rerata is not None else 0.0, np.float32)).reshape(1, -1, 1, 1)
            s = torch.as_tensor(np.asarray(simpangan if simpangan is not None else 1.0, np.float32)).reshape(1, -1, 1, 1)
            self.register_buffer("rerata", r)
            self.register_buffer("simpangan", s)

        def forward(self, citra):
            return self.inti((citra - self.rerata) / self.simpangan)

    return BungkusNormalisasi(model, rerata, simpangan)


def ekspor(model, path_onnx, rerata=None, simpangan=None, opset: int = 17) -> Path:
    """Ekspor model PyTorch (masukan [N,3,224,224]) ke ONNX dan cek hasilnya sama dengan PyTorch."""
    import torch

    path_onnx = Path(path_onnx)
    path_onnx.parent.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()
    dibungkus = _bungkus(model, rerata, simpangan).eval()
    contoh = torch.rand(2, 3, 224, 224)
    argumen = dict(input_names=["citra"], output_names=["jumlah"],
                   dynamic_axes={"citra": {0: "n"}, "jumlah": {0: "n"}}, opset_version=opset)
    try:
        torch.onnx.export(dibungkus, (contoh,), str(path_onnx), dynamo=False, **argumen)
    except TypeError:  # torch lama tanpa argumen dynamo
        torch.onnx.export(dibungkus, (contoh,), str(path_onnx), **argumen)

    import onnxruntime as ort

    sesi = ort.InferenceSession(str(path_onnx), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        acuan = dibungkus(contoh).numpy()
    hasil = sesi.run(None, {"citra": contoh.numpy()})[0]
    if hasil.shape[1:] != (8,):
        raise ValueError(f"keluaran ONNX berbentuk {hasil.shape}, seharusnya (N, 8)")
    selisih = float(np.abs(hasil - acuan).max())
    print(f"[onnx] {path_onnx}  {path_onnx.stat().st_size / 1024:.1f} KB  (selisih maks vs PyTorch {selisih:.2e})")
    if selisih > 1e-3:
        print("[onnx] PERINGATAN: keluaran ONNX berbeda dari PyTorch, cek model.eval() dan lapisan khusus", file=sys.stderr)
    return path_onnx


def ukur(path_onnx, n: int = 100, pemanasan: int = 10) -> dict:
    """Latensi satu citra (batch 1) di CPU, median dari n kali jalan."""
    import onnxruntime as ort

    path_onnx = Path(path_onnx)
    sesi = ort.InferenceSession(str(path_onnx), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).random((1, 3, 224, 224), dtype=np.float32)
    for _ in range(pemanasan):
        sesi.run(None, {"citra": x})
    waktu = []
    for _ in range(n):
        t0 = time.perf_counter()
        keluar = sesi.run(None, {"citra": x})[0]
        waktu.append((time.perf_counter() - t0) * 1000)
    if keluar.shape != (1, 8):
        raise ValueError(f"{path_onnx}: keluaran {keluar.shape}, seharusnya (1, 8)")
    return {"ukuran_kb": round(path_onnx.stat().st_size / 1024, 1),
            "latensi_ms_median": round(float(np.median(waktu)), 2),
            "latensi_ms_p90": round(float(np.percentile(waktu, 90)), 2), "n": n}


def ukur_python(fungsi_prediksi, berkas_model: list, n: int = 50) -> dict:
    """Untuk model yang tidak bisa jadi ONNX (mis. sklearn + fitur HOG).
    fungsi_prediksi menerima numpy [1,3,224,224] dan mengembalikan 8 angka; ukuran = total berkas model."""
    x = np.random.default_rng(0).random((1, 3, 224, 224), dtype=np.float32)
    for _ in range(5):
        fungsi_prediksi(x)
    waktu = []
    for _ in range(n):
        t0 = time.perf_counter()
        fungsi_prediksi(x)
        waktu.append((time.perf_counter() - t0) * 1000)
    return {"ukuran_kb": round(sum(Path(b).stat().st_size for b in berkas_model) / 1024, 1),
            "latensi_ms_median": round(float(np.median(waktu)), 2),
            "latensi_ms_p90": round(float(np.percentile(waktu, 90)), 2), "n": n, "catatan": "bukan ONNX"}


def main() -> None:
    berkas = [Path(p) for p in sys.argv[1:]]
    if not berkas:
        sys.exit("pakai: python alat/onnx_ukur.py models/*/model.onnx")
    perangkat = f"{platform.node()} | {platform.processor() or platform.machine()} | {os.cpu_count()} core"
    hasil = {}
    for b in berkas:
        nim = b.resolve().parent.name
        hasil[nim] = {"berkas": b.as_posix(), **ukur(b)}
        print(f"{nim:12s} {hasil[nim]['ukuran_kb']:10.1f} KB {hasil[nim]['latensi_ms_median']:9.2f} ms")

    out = AKAR / "reports"
    out.mkdir(exist_ok=True)
    (out / "ukuran_latensi_onnx.json").write_text(
        json.dumps({"perangkat": perangkat, "model": hasil}, indent=2), encoding="utf-8")
    baris = ["| NIM | Berkas | Ukuran (KB) | Latensi median (ms) | Latensi p90 (ms) |", "|---|---|---|---|---|"]
    baris += [f"| {k} | `{v['berkas']}` | {v['ukuran_kb']} | {v['latensi_ms_median']} | {v['latensi_ms_p90']} |"
              for k, v in hasil.items()]
    (out / "ukuran_latensi_onnx.md").write_text(
        f"# Ukuran dan latensi ONNX\n\nDiukur di: {perangkat}. Batch 1, CPU, median dari 100 kali.\n\n"
        + "\n".join(baris) + "\n", encoding="utf-8")
    print(f"\n→ reports/ukuran_latensi_onnx.md  (diukur di {perangkat})")


if __name__ == "__main__":
    main()
