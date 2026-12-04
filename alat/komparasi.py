"""Tabel komparasi tim dari prediksi per seed. Semua jalur dihitung dengan cara yang sama.

    python alat/komparasi.py
    python alat/komparasi.py --nama 123450007=CNN 123450075=TL 123450064=Transformer

Membaca results/<folder>/pred_val_seed*.npy dan pred_test_seed*.npy (folder apa pun di results/,
termasuk pembanding non-DL), metrics_seed*.json, reports/ukuran_latensi_onnx.json, dan
results/<folder>/latensi.json (untuk model yang bukan ONNX) bila ada.
Hasil: reports/komparasi_tim.md dan reports/komparasi_tim.csv

Metrik:
  MAE            rata-rata |label - prediksi| atas 8 kelas dan semua citra
  ketepatan      proporsi citra yang prediksinya (dibulatkan, minimal 0) sama persis di 8 kelas
  rata-rata ± simpangan baku dari seed yang tersedia
Patokan: tebak nol (semua kelas 0) dan tebak rata-rata data latih.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402


def metrik(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.asarray(p, dtype=np.float32).reshape(len(y), -1)
    if p.shape != y.shape:
        raise ValueError(f"prediksi {p.shape} tidak cocok dengan label {y.shape}")
    bulat = np.clip(np.rint(p), 0, None)
    return {"mae": float(np.abs(p - y).mean()), "mae_kelas": np.abs(p - y).mean(axis=0),
            "tepat": float((bulat == y).all(axis=1).mean())}


def ringkas(nilai: list[float], angka: int = 3) -> str:
    if not nilai:
        return "-"
    if len(nilai) == 1:
        return f"{nilai[0]:.{angka}f}"
    return f"{np.mean(nilai):.{angka}f} ± {np.std(nilai, ddof=1):.{angka}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nama", nargs="*", default=[], help="label jalur, mis. 123450007=CNN")
    ap.add_argument("--uji", action="store_true",
                    help="sertakan data uji: HANYA untuk evaluasi final oleh Penjaga Data, bukan Sprint 2")
    a = ap.parse_args()
    nama = dict(x.split("=", 1) for x in a.nama)

    _, ytr, _, yva, _, yte = data.muat()
    kelas = list(data.KELAS_OBJEK)
    ytr, yva = np.asarray(ytr, np.float32), np.asarray(yva, np.float32)
    yte = None if yte is None else np.asarray(yte, np.float32)

    baris = []   # (label, folder, ringkasan dict)
    patokan = {"tebak nol": np.zeros(8, np.float32), "tebak rata-rata latih": ytr.mean(0)}
    for label, v in patokan.items():
        r = {"val": [metrik(yva, np.tile(v, (len(yva), 1)))]}
        if a.uji and yte is not None:
            r["test"] = [metrik(yte, np.tile(v, (len(yte), 1)))]
        baris.append((f"Patokan: {label}", "-", r, {}))

    onnx_info = {}
    p_onnx = AKAR / "reports" / "ukuran_latensi_onnx.json"
    if p_onnx.exists():
        onnx_info = json.loads(p_onnx.read_text("utf-8")).get("model", {})

    hash_terlihat = {}
    for folder in sorted(p for p in (AKAR / "results").iterdir() if p.is_dir()):
        seed_val = {int(re.search(r"seed(\d+)", f.name).group(1)): f for f in folder.glob("pred_val_seed*.npy")}
        if not seed_val:
            continue
        r = {"val": [], "test": [], "seed": sorted(seed_val)}
        model_nama, durasi = "", []
        for s in sorted(seed_val):
            r["val"].append(metrik(yva, np.load(seed_val[s])))
            f_test = folder / f"pred_test_seed{s}.npy"
            if a.uji and yte is not None and f_test.exists():
                r["test"].append(metrik(yte, np.load(f_test)))
            f_m = folder / f"metrics_seed{s}.json"
            if f_m.exists():
                m = json.loads(f_m.read_text("utf-8"))
                model_nama = m.get("model", model_nama)
                durasi.append(float(m.get("durasi_detik", 0)))
                hash_terlihat.setdefault(m.get("data_hash", "?"), []).append(f"{folder.name}/seed{s}")
        label = nama.get(folder.name, model_nama or folder.name)
        info_onnx = onnx_info.get(folder.name, {})
        if not info_onnx and (folder / "latensi.json").exists():   # mis. pembanding non-DL (bukan ONNX)
            info_onnx = json.loads((folder / "latensi.json").read_text("utf-8"))
        baris.append((label, folder.name, r, {"durasi": durasi, "onnx": info_onnx}))

    # tabel utama
    ada_uji = any(r.get("test") for _, _, r, _ in baris)
    bagian = "uji" if ada_uji else "validasi"
    kunci = "test" if ada_uji else "val"
    md = [f"# Komparasi Tim 19\n",
          f"Data {bagian} `LIPATAN={getattr(data, 'INFO_SPLIT', {}).get('lipatan', 0)}`. "
          f"Angka: rata-rata ± simpangan baku antar seed. Dibangkitkan `alat/komparasi.py`.\n",
          f"| Jalur | Folder | Seed | MAE {bagian} | Ketepatan susunan {bagian} |" + (" MAE validasi |" if ada_uji else "")
          + " ONNX (KB) | Latensi (ms) | Durasi latih (s) |",
          "|---|---|---|---|---|" + ("---|" if ada_uji else "") + "---|---|---|"]
    csv_baris = []
    for label, folder, r, info in baris:
        uji = r.get(kunci, [])
        onnx = info.get("onnx", {})
        md.append(f"| {label} | {folder} | {len(r.get('seed', [])) or '-'} | {ringkas([m['mae'] for m in uji])} | "
                  f"{ringkas([m['tepat'] for m in uji])} | "
                  + (f"{ringkas([m['mae'] for m in r['val']])} | " if ada_uji else "") +
                  f"{onnx.get('ukuran_kb', '-')} | {onnx.get('latensi_ms_median', '-')} | "
                  f"{ringkas(info.get('durasi', []), 0) if info.get('durasi') else '-'} |")
        mk = np.mean([m["mae_kelas"] for m in uji], axis=0) if uji else [np.nan] * 8
        csv_baris.append({"jalur": label, "folder": folder, "n_seed": len(r.get("seed", [])),
                          f"mae_{kunci}": np.mean([m["mae"] for m in uji]) if uji else "",
                          f"ketepatan_{kunci}": np.mean([m["tepat"] for m in uji]) if uji else "",
                          "mae_val": np.mean([m["mae"] for m in r["val"]]),
                          **{f"mae_{kunci}_{k.replace(' ', '_')}": round(float(v), 4) for k, v in zip(kelas, mk)},
                          "onnx_kb": onnx.get("ukuran_kb", ""), "latensi_ms": onnx.get("latensi_ms_median", "")})

    md += [f"\n## MAE per kelas ({bagian}, rata-rata antar seed)\n",
           "| Jalur | " + " | ".join(kelas) + " |", "|---|" + "---|" * len(kelas)]
    for label, _, r, _ in baris:
        uji = r.get(kunci, [])
        if uji:
            mk = np.mean([m["mae_kelas"] for m in uji], axis=0)
            md.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in mk) + " |")

    if len(hash_terlihat) > 1:
        md.append("\n**PERINGATAN: `data_hash` tidak sama antar hasil:**\n")
        md += [f"- `{h}`: {', '.join(v)}" for h, v in hash_terlihat.items()]
    md.append(f"\nSusunan uji: {' '.join(getattr(data, 'INFO_SPLIT', {}).get('uji', []))}  \n"
              f"Susunan validasi: {' '.join(getattr(data, 'INFO_SPLIT', {}).get('val', []))}")

    out = AKAR / "reports"
    out.mkdir(exist_ok=True)
    (out / "komparasi_tim.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with (out / "komparasi_tim.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_baris[0]))
        w.writeheader()
        w.writerows(csv_baris)
    print("\n".join(md))
    print("\n→ reports/komparasi_tim.md, reports/komparasi_tim.csv")


if __name__ == "__main__":
    main()
