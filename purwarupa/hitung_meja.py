"""Purwarupa Tim 19: penghitung barang tertinggal di meja.

Dari foto (satu berkas atau satu folder):
    python purwarupa/hitung_meja.py --model models/<nim>/model.onnx --citra data/raw/kamera/xxx.jpg
    python purwarupa/hitung_meja.py --model models/<nim>/model.onnx --citra folder_foto/ --simpan hasil_purwarupa/
Demo pada data uji (tebakan dibandingkan label, citra beranotasi disimpan):
    python purwarupa/hitung_meja.py --model models/<nim>/model.onnx --contoh-uji 8 --simpan hasil_purwarupa/
Dari kamera langsung (butuh: pip install opencv-python), tekan q untuk keluar:
    python purwarupa/hitung_meja.py --model models/<nim>/model.onnx --kamera 0

Alur: citra 1280x720 -> crop area A3 (CROP_A3 di src/protokol/data.py) -> 224x224 -> model ONNX
      -> jumlah per kelas (dibulatkan) -> daftar barang + peringatan bila meja tidak kosong.
Model ONNX mengikuti kontrak alat/onnx_ukur.py, jadi model jalur mana pun bisa dipakai.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

KELAS = list(data.KELAS_OBJEK)


def siapkan(img: Image.Image) -> np.ndarray:
    if data.CROP_A3 is None:
        sys.exit("CROP_A3 di src/protokol/data.py belum diisi")
    img = img.convert("RGB").crop(data.CROP_A3).resize((224, 224), Image.Resampling.BILINEAR)
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def ke_daftar(jumlah: np.ndarray) -> tuple[list[str], int]:
    n = np.clip(np.rint(jumlah), 0, None).astype(int)
    return [f"{v} {k}" for k, v in zip(KELAS, n) if v > 0], int(n.sum())


def pesan(daftar: list[str], total: int) -> str:
    if total == 0:
        return "Meja bersih, tidak ada barang tertinggal."
    return f"PERINGATAN: {total} barang tertinggal di meja: " + ", ".join(daftar)


def gambar_hasil(img: Image.Image, teks: list[str]) -> Image.Image:
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    if data.CROP_A3 is not None and img.size == (1280, 720):
        d.rectangle(data.CROP_A3, outline=(255, 0, 0), width=4)
    try:
        huruf = ImageFont.load_default(size=26)
    except TypeError:  # Pillow lama
        huruf = ImageFont.load_default()
    tinggi = 36 * len(teks) + 14
    d.rectangle((0, 0, img.width, tinggi), fill=(0, 0, 0))
    for i, t in enumerate(teks):
        d.text((12, 8 + 36 * i), t, font=huruf, fill=(255, 80, 80) if t.startswith("PERINGATAN") else (255, 255, 255))
    return img


def dari_berkas(sesi, citra: Path, simpan: Path | None) -> None:
    berkas = sorted(p for p in citra.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if citra.is_dir() else [citra]
    if simpan:
        simpan.mkdir(parents=True, exist_ok=True)
    for b in berkas:
        img = Image.open(b)
        t0 = time.perf_counter()
        jumlah = sesi.run(None, {"citra": siapkan(img)})[0][0]
        ms = (time.perf_counter() - t0) * 1000
        daftar, total = ke_daftar(jumlah)
        print(f"{b.name}: {pesan(daftar, total)}  ({ms:.0f} ms)")
        if simpan:
            gambar_hasil(img, [f"Barang di meja: {', '.join(daftar) or '-'}", pesan(daftar, total)]).save(simpan / b.name)


def dari_kamera(sesi, indeks: int, jendela: int) -> None:
    import cv2

    kam = cv2.VideoCapture(indeks)
    kam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    riwayat: deque = deque(maxlen=jendela)   # median beberapa tebakan terakhir supaya angka tidak berkedip
    teks = ["menunggu..."]
    terakhir = 0.0
    while True:
        ok, bingkai = kam.read()
        if not ok:
            sys.exit("kamera tidak terbaca")
        img = Image.fromarray(cv2.cvtColor(bingkai, cv2.COLOR_BGR2RGB))
        if time.time() - terakhir >= 0.5:
            terakhir = time.time()
            riwayat.append(sesi.run(None, {"citra": siapkan(img)})[0][0])
            daftar, total = ke_daftar(np.median(np.stack(riwayat), axis=0))
            teks = [f"Barang di meja: {', '.join(daftar) or '-'}", pesan(daftar, total)]
        tampil = cv2.cvtColor(np.asarray(gambar_hasil(img, teks)), cv2.COLOR_RGB2BGR)
        cv2.imshow("Tim 19 - penghitung barang tertinggal (q = keluar)", tampil)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    kam.release()
    cv2.destroyAllWindows()


def contoh_uji(sesi, n: int, simpan: Path | None) -> None:
    _, _, _, _, Xte, yte = data.muat()
    if Xte is None:
        sys.exit("data.muat() tidak mengembalikan data uji")
    pilih = np.random.default_rng(0).choice(len(Xte), size=min(n, len(Xte)), replace=False)
    if simpan:
        simpan.mkdir(parents=True, exist_ok=True)
    benar = 0
    for i in pilih:
        x = np.asarray(Xte[i:i + 1], dtype=np.float32)
        tebak, total = ke_daftar(sesi.run(None, {"citra": x})[0][0])
        label, _ = ke_daftar(np.asarray(yte[i]))
        cocok = tebak == label
        benar += cocok
        print(f"citra uji {i:4d} | label: {', '.join(label) or '-':45s} | tebakan: {', '.join(tebak) or '-':45s} | {'COCOK' if cocok else 'beda'}")
        if simpan:
            img = Image.fromarray((x[0].transpose(1, 2, 0) * 255).astype(np.uint8)).resize((672, 672))
            gambar_hasil(img, [f"Label  : {', '.join(label) or '-'}", f"Tebakan: {', '.join(tebak) or '-'}",
                               pesan(tebak, total)]).save(simpan / f"uji_{i:04d}.png")
    print(f"\n{benar}/{len(pilih)} citra tebakannya sama persis dengan label")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="berkas .onnx")
    ap.add_argument("--citra", type=Path, help="satu foto atau folder foto")
    ap.add_argument("--simpan", type=Path, help="folder untuk menyimpan foto beranotasi")
    ap.add_argument("--kamera", type=int, help="indeks kamera, biasanya 0")
    ap.add_argument("--contoh-uji", type=int, help="demo: ambil N citra acak dari data uji, bandingkan dengan label")
    ap.add_argument("--jendela", type=int, default=5, help="jumlah tebakan terakhir yang di-median (mode kamera)")
    a = ap.parse_args()

    import onnxruntime as ort

    sesi = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    if a.kamera is not None:
        dari_kamera(sesi, a.kamera, a.jendela)
    elif a.contoh_uji:
        contoh_uji(sesi, a.contoh_uji, a.simpan)
    elif a.citra is not None:
        dari_berkas(sesi, a.citra, a.simpan)
    else:
        ap.error("isi --citra, --contoh-uji, atau --kamera")


if __name__ == "__main__":
    main()
