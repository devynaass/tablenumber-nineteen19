import numpy as np
import pandas as pd
from src.common import manifest, split
from src.protokol import data


def test_pemisahan_susunan_tanpa_kebocoran():
    df = pd.read_csv(manifest.AKAR / 'data/raw/sesi-20261116-165743/label.csv')
    susunan_unik = np.sort(df['susunan'].str.split(':').str[0].str.strip().unique())
    assert len(susunan_unik) == 30

    rng = np.random.default_rng(split.SEED_SPLIT)
    lipatan = np.array_split(rng.permutation(susunan_unik), 3)
    uji = lipatan[0]
    sisa = np.sort(np.setdiff1d(susunan_unik, uji))
    idx_latih, idx_val = split.indeks(len(sisa), porsi_val=0.2)
    latih, val = sisa[idx_latih], sisa[idx_val]

    assert len(latih) == 16 and len(val) == 4 and len(uji) == 10
    assert len(set(latih) & set(val)) == 0
    assert len(set(latih) & set(uji)) == 0
    assert len(set(val) & set(uji)) == 0


def test_pemotong_roi_dan_dimensi_data():
    assert list(data.CROP_A3) == [173, 116, 611, 355]
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    assert Xtr.shape[1:] == (3, 224, 224)
    assert Xva.shape[1:] == (3, 224, 224)
    assert ytr.shape == (len(Xtr), 8)
    assert yva.shape == (len(Xva), 8)
    assert float(Xtr.min()) >= 0.0 and float(Xtr.max()) <= 1.0
