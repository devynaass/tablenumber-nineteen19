"""Tulis ulang metrics.json TANPA metrik uji, dari prediksi validasi yang sudah tersimpan (tanpa melatih ulang).

    python alat/nilai_ulang_val.py <nim>

Membaca results/<nim>/pred_val_seed<s>.npy dan metrics_seed<s>.json (untuk model, durasi, perangkat),
memanggil src.common.evaluate tanpa --pred-test, lalu menimpa metrics_seed<s>.json.
Setelah selesai, results/<nim>/metrics.json berisi seed terbesar (val saja).
Berkas pred_test*.npy TIDAK dihapus otomatis: keluarkan dari repo dengan git rm (lihat pesan di akhir).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parents[1]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("pakai: python alat/nilai_ulang_val.py <nim>")
    nim = sys.argv[1]
    folder = AKAR / "results" / nim
    seed = sorted(int(re.search(r"seed(\d+)", f.name).group(1)) for f in folder.glob("pred_val_seed*.npy"))
    if not seed:
        sys.exit(f"tidak ada pred_val_seed*.npy di {folder}")
    for s in seed:
        lama = json.loads((folder / f"metrics_seed{s}.json").read_text("utf-8"))
        perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", nim, "--model", str(lama.get("model", "")),
                    "--seed", str(s), "--pred-val", str(folder / f"pred_val_seed{s}.npy"),
                    "--durasi", f"{float(lama.get('durasi_detik', 0)):.1f}", "--perangkat", str(lama.get("perangkat", ""))]
        subprocess.run(perintah, check=True, cwd=AKAR)
        shutil.copy2(folder / "metrics.json", folder / f"metrics_seed{s}.json")
        baru = json.loads((folder / "metrics.json").read_text("utf-8"))
        sisa_uji = [k for k in baru.get("metrik", {}) if k.startswith("test")]
        print(f"seed {s}: val_mae {baru['metrik'].get('val_mae')}  data_hash {baru.get('data_hash')}"
              + (f"  MASIH ADA {sisa_uji}" if sisa_uji else ""))
    uji = sorted(p.name for p in folder.glob("pred_test*.npy"))
    if uji:
        print(f"\nKeluarkan prediksi uji dari repo:\n  git rm --cached " + " ".join(f"results/{nim}/{n}" for n in uji)
              + f"\n  (berkasnya tetap di laptop; pindahkan ke luar repo kalau perlu)")


if __name__ == "__main__":
    main()
