"""Goruntu bozulmalari ve HOG+LBP oznitelik cikarimi.

Bozulmalar yalnizca TEST goruntulerine uygulanir (model temiz veriyle egitilir).
Her goruntu-bozulma cifti icin rastgele tohum sabittir, sonuclar tekrarlanabilir.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.feature import hog, local_binary_pattern
from skimage.transform import resize

KOK = Path(__file__).resolve().parents[1]

# hafif ve kademeli seviyeler (gurultu sigmasi 0-255 olceginde, bulaniklik sigmasi piksel)
KOSULLAR = ["temiz",
            "gurultu5", "gurultu10", "gurultu20", "gurultu30",
            "bulanik0.5", "bulanik1", "bulanik1.5", "bulanik2"]


def boz(x, kosul, tohum):
    if kosul == "temiz":
        return x
    if kosul.startswith("gurultu"):
        s = float(kosul[7:]) / 255
        return np.clip(x + np.random.default_rng(tohum).normal(0, s, x.shape), 0, 1)
    if kosul.startswith("bulanik"):
        return gaussian_filter(x, float(kosul[7:]))
    raise ValueError(kosul)


def oznitelik(x):
    """HOG (64x64'e kucultulmus, 9 yon, 16x16 hucre) + LBP (P=8, R=1, uniform, 10 kutu)."""
    s = resize(x, (64, 64), anti_aliasing=True)
    h = hog(s, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    lbp = local_binary_pattern((x * 255).round().astype(np.uint8), 8, 1, "uniform")
    lh, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    return np.concatenate([h, lh])


def _tek(i, yol):
    x = np.asarray(Image.open(KOK / yol).convert("L"), dtype=np.float32) / 255
    return [oznitelik(boz(x, k, 100_000 * ki + i)) for ki, k in enumerate(KOSULLAR)]


def hepsi(df=None, cikti=KOK / "results" / "ozellikler.npz"):
    if cikti.exists():
        d = np.load(cikti)
        return {k: d[k] for k in KOSULLAR}
    df = df if df is not None else pd.read_csv(KOK / "data" / "neu_tablo.csv")
    r = Parallel(n_jobs=-1)(delayed(_tek)(i, y) for i, y in enumerate(df.dosya))
    F = {k: np.stack([ri[ki] for ri in r]).astype(np.float32) for ki, k in enumerate(KOSULLAR)}
    np.savez_compressed(cikti, **F)
    return F


if __name__ == "__main__":
    F = hepsi()
    print({k: v.shape for k, v in F.items()})
