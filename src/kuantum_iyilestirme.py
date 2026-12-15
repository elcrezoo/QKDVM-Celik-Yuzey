"""Kuantum cekirdegi iyilestirme denemesi (tam veri, 2 x 5 katli CV; tam_veri.py ile ayni katlar).

Varyantlar:
  ZZ-r2-8q   : temel model (ZZ haritasi, 2 tekrar, 8 kubit, sadakat cekirdegi)
  ZZ-r1-8q   : daha sig harita (1 tekrar)
  Z-8q       : dolasiksiz harita (yalnizca tek kubit donmeleri)
  PQK-8q     : projeksiyonlu kuantum cekirdegi (Huang vd. 2021): ZZ-r2 durumunun tek kubitlik
               indirgenmis yogunluk matrislerinden <X>,<Y>,<Z> -> RBF
  ZZ-r2-12q  : daha fazla kubit (PCA 12)
  RBF-8 / RBF-12 : ayni girdilerde klasik karsilastirma
Ayrica karisiklik matrisi icin temiz testteki tahminler kaydedilir.
Cikti: results/iyilestirme.csv, results/tahminler.csv
"""
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent))
from deney import BW, C_Q, IZGARA, donustur  # noqa: E402
from ozellik import hepsi  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
TEST_KOS = ["temiz", "gurultu5", "gurultu10", "bulanik0.5", "bulanik1"]
GAMMA_PQK = [0.05, 0.2, 0.5, 1, 2, 5]


def _hadamard(V, q):
    """Tum kubitlere Hadamard: hizli Walsh-Hadamard donusumu (satir basina bir durum)."""
    n = len(V); V = V.reshape(n, *([2] * q))
    for a in range(1, q + 1):
        V0, V1 = np.take(V, 0, axis=a), np.take(V, 1, axis=a)
        V = np.stack([V0 + V1, V0 - V1], axis=a) / np.sqrt(2)
    return V.reshape(n, -1)


def durumlar(X, q, harita, bw):
    """Qiskit zz_feature_map / z_feature_map ile ayni durum vektorleri (global faz haric), numpy ile hizli hesap.

    Her katman: H^q ardindan kosegen faz  sum_i 2 phi_i b_i + sum_{i<j} 2 phi_ij (b_i XOR b_j),
    phi_i = x_i, phi_ij = (pi - x_i)(pi - x_j) (Qiskit varsayilani, 'full' dolanma).
    """
    Xs = X * bw * np.pi; n, N = len(X), 2 ** q
    bits = ((np.arange(N)[:, None] >> np.arange(q)[None]) & 1).astype(float)  # (N, q), kubit i = bit i
    faz = 2 * Xs @ bits.T
    if harita in ("zz2", "zz1", "zz2lin"):
        ciftler = [(i, i + 1) for i in range(q - 1)] if harita == "zz2lin" else [(i, j) for i in range(q) for j in range(i + 1, q)]
        for i, j in ciftler:
            if True:
                faz += 2 * ((np.pi - Xs[:, i]) * (np.pi - Xs[:, j]))[:, None] * np.abs(bits[:, i] - bits[:, j])[None]
    reps = 1 if harita == "zz1" else 2   # zz2lin: 2 katman, yalnız komşu kubit çiftleri (donanıma uygun)
    V = np.zeros((n, N), complex); V[:, 0] = 1
    D = np.exp(1j * faz)
    for _ in range(reps):
        V = _hadamard(V, q) * D
    return V


def sadakat(S1, S2):
    return np.abs(S1 @ S2.conj().T) ** 2


def pauli_ozellik(S, q):
    out = []
    for a in range(q):
        psi = np.moveaxis(S.reshape([len(S)] + [2] * q), a + 1, 1).reshape(len(S), 2, -1)
        rho = np.einsum("nik,njk->nij", psi, psi.conj())
        out += [2 * rho[:, 0, 1].real, 2 * rho[:, 1, 0].imag, (rho[:, 0, 0] - rho[:, 1, 1]).real]
    return np.stack(out, 1)


def pqk(P1, P2, g):
    d = (P1 ** 2).sum(1)[:, None] + (P2 ** 2).sum(1)[None] - 2 * P1 @ P2.T
    return np.exp(-g * np.maximum(d, 0))


def kat_isi(kat, tr, te):
    df = pd.read_csv(KOK / "data" / "neu_tablo.csv"); F = hepsi(); y = df.y.values
    cv = StratifiedKFold(3, shuffle=True, random_state=kat); sat, tah = [], []

    def kaydet(ad, q, tahmin_f, sure, ek=None):
        for k in TEST_KOS:
            t = tahmin_f(k)
            sat.append(dict(kat=kat, model=ad, kubit=q, kosul=k, f1=f1_score(y[te], t, average="macro"), sure_s=sure, **(ek or {})))
            if k == "temiz":
                tah.extend(dict(kat=kat, model=ad, gercek=int(a), tahmin=int(b)) for a, b in zip(y[te], t))

    sc = StandardScaler().fit(F["temiz"][tr]); t0 = time.time()
    g = GridSearchCV(SVC(), {"C": [1, 10, 100], "gamma": ["scale", 1e-3, 1e-2]}, cv=cv).fit(sc.transform(F["temiz"][tr]), y[tr])
    kaydet("RBF-tam", 334, lambda k: g.predict(sc.transform(F[k][te])), time.time() - t0)
    for q in [8, 12]:
        Ptr, Pte = donustur(F["temiz"][tr], {k: F[k][te] for k in TEST_KOS}, q, kat)
        t0 = time.time(); g8 = GridSearchCV(SVC(), IZGARA["rbf"], cv=cv).fit(Ptr, y[tr])
        kaydet(f"RBF-{q}", q, lambda k, g8=g8, Pte=Pte: g8.predict(Pte[k]), time.time() - t0)
        if q == 8:
            for ad, izg in [("Dogrusal-8", IZGARA["dogrusal"]), ("Polinom-8", IZGARA["polinom"])]:
                t0 = time.time(); gg = GridSearchCV(SVC(), izg, cv=cv).fit(Ptr, y[tr])
                kaydet(ad, q, lambda k, gg=gg, Pte=Pte: gg.predict(Pte[k]), time.time() - t0)
        haritalar = ["zz2", "zz1", "z", "pqk"] if q == 8 else ["zz2"]
        for h in haritalar:
            t0 = time.time(); en = None
            for bw in BW:
                Str = durumlar(Ptr, q, "zz2" if h == "pqk" else h, bw)
                if h == "pqk":
                    Ftr = pauli_ozellik(Str, q)
                    for gm in GAMMA_PQK:
                        gq = GridSearchCV(SVC(kernel="precomputed"), {"C": C_Q}, cv=cv).fit(pqk(Ftr, Ftr, gm), y[tr])
                        if en is None or gq.best_score_ > en[0]:
                            en = (gq.best_score_, bw, gq, Ftr, gm)
                else:
                    gq = GridSearchCV(SVC(kernel="precomputed"), {"C": C_Q}, cv=cv).fit(sadakat(Str, Str), y[tr])
                    if en is None or gq.best_score_ > en[0]:
                        en = (gq.best_score_, bw, gq, Str, None)
            _, bw, gq, Atr, gm = en; sure = time.time() - t0
            ad = {"zz2": f"ZZ-r2-{q}q", "zz1": "ZZ-r1-8q", "z": "Z-8q", "pqk": "PQK-8q"}[h]
            if h == "pqk":
                f = lambda k, gq=gq, bw=bw, Atr=Atr, gm=gm, Pte=Pte: gq.predict(pqk(pauli_ozellik(durumlar(Pte[k], q, "zz2", bw), q), Atr, gm))
            else:
                f = lambda k, gq=gq, bw=bw, Atr=Atr, h=h, Pte=Pte: gq.predict(sadakat(durumlar(Pte[k], q, h, bw), Atr))
            kaydet(ad, q, f, sure, {"bw": bw, "gamma_pqk": gm})
    print("kat", kat, flush=True)
    return sat, tah


if __name__ == "__main__":
    df = pd.read_csv(KOK / "data" / "neu_tablo.csv"); hepsi()
    katlar = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0).split(df, df.y))
    if len(sys.argv) > 1 and sys.argv[1] == "dene":
        katlar = katlar[:1]
    out = Parallel(n_jobs=10)(delayed(kat_isi)(i, tr, te) for i, (tr, te) in enumerate(katlar))
    pd.DataFrame([x for s, _ in out for x in s]).to_csv(KOK / "results" / "iyilestirme.csv", index=False)
    pd.DataFrame([x for _, t in out for x in t]).to_csv(KOK / "results" / "tahminler.csv", index=False)
    print("bitti")
