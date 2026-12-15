"""Ana deney: 4 cekirdek (dogrusal, polinom, RBF, kuantum ZZ) x DVM siniflandirma + sinif ici DVR.

Protokol (her tekrar icin):
  * her siniftan 100 goruntu sabit test kumesi (toplam 600), kalan havuzdan sinif basina
    n_egitim in {10, 20, 50, 100} goruntu egitim kumesi
  * StandardScaler -> PCA (q in {4, 8}) -> MinMaxScaler(-1, 1); hepsi yalnizca egitim verisine oturtulur
  * hiperparametreler egitim kumesinde 3 katli capraz dogrulama ile secilir
  * kuantum cekirdek: ZZ oznitelik haritasi (reps=2), tam durum vektoru simulasyonu,
    girdi x * bw * pi; bant genisligi bw ic capraz dogrulamayla secilir
  * test, temiz + 8 bozulma kosulunda degerlendirilir (model temiz veriyle egitilir)
Ciktilar: results/siniflandirma.csv, results/regresyon.csv
Kullanim: python src/deney.py [tekrar_sayisi] [n_jobs]
"""
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, SVR

sys.path.insert(0, str(Path(__file__).parent))
from ozellik import KOSULLAR, hepsi  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
N_TEST = 100
N_EGITIM = [10, 20, 50, 100]
BOYUTLAR = [4, 8]
BW = [0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8]
IZGARA = {
    "dogrusal": {"kernel": ["linear"], "C": [0.1, 1, 10, 100]},
    "polinom": {"kernel": ["poly"], "C": [0.1, 1, 10, 100], "degree": [2, 3], "gamma": ["scale"]},
    "rbf": {"kernel": ["rbf"], "C": [1, 10, 100, 1000], "gamma": ["scale", 0.1, 0.3, 1, 3]},
}
C_Q = [1, 10, 100, 1000]
EPS = [0.01, 0.05]


class KuantumCekirdek:
    """ZZ oznitelik haritali sadakat (fidelity) cekirdegi, durum vektoru ile tam hesap.

    K(x, x') = |<phi(x)|phi(x')>|^2. Qiskit ML FidelityStatevectorKernel kullanilir.
    """

    def __init__(self, q):
        from qiskit.circuit.library import zz_feature_map
        from qiskit_machine_learning.kernels import FidelityStatevectorKernel
        self.k = FidelityStatevectorKernel(feature_map=zz_feature_map(q, reps=2))

    def __call__(self, A, B=None, bw=0.1):
        s = bw * np.pi
        return self.k.evaluate(A * s) if B is None else self.k.evaluate(A * s, B * s)


def cka(K1, K2):
    n = len(K1); H = np.eye(n) - 1.0 / n
    a, b = H @ K1 @ H, H @ K2 @ H
    return float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))


def donustur(Xtr, Xte_dict, q, tohum):
    sc = StandardScaler().fit(Xtr)
    p = PCA(q, random_state=tohum).fit(sc.transform(Xtr))
    mm = MinMaxScaler((-1, 1)).fit(p.transform(sc.transform(Xtr)))
    f = lambda X: np.clip(mm.transform(p.transform(sc.transform(X))), -1.5, 1.5)
    return f(Xtr), {k: f(v) for k, v in Xte_dict.items()}


def bolme(y, tekrar):
    rng = np.random.default_rng(tekrar)
    te, havuz = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0]); te.append(idx[:N_TEST]); havuz.append(idx[N_TEST:])
    return np.concatenate(te), havuz


def siniflandirma(F, y, tekrar, ntr):
    te, havuz = bolme(y, tekrar)
    tr = np.concatenate([h[:ntr] for h in havuz])
    cv = StratifiedKFold(3, shuffle=True, random_state=tekrar)
    sat = []
    # referans: tam oznitelik (334 boyut) + RBF
    sc = StandardScaler().fit(F["temiz"][tr])
    g = GridSearchCV(SVC(), {"C": [1, 10, 100], "gamma": ["scale", 1e-3, 1e-2]}, cv=cv).fit(sc.transform(F["temiz"][tr]), y[tr])
    for k in KOSULLAR:
        tah = g.predict(sc.transform(F[k][te]))
        sat.append(dict(tekrar=tekrar, n_egitim=ntr, boyut="tam", cekirdek="rbf", kosul=k,
                        f1=f1_score(y[te], tah, average="macro"), dogruluk=accuracy_score(y[te], tah)))
    for q in BOYUTLAR:
        Ptr, Pte = donustur(F["temiz"][tr], {k: F[k][te] for k in KOSULLAR}, q, tekrar)
        tahminler = {}
        for ad, izg in IZGARA.items():
            t0 = time.time(); g = GridSearchCV(SVC(), izg, cv=cv).fit(Ptr, y[tr]); sure = time.time() - t0
            for k in KOSULLAR:
                tah = g.predict(Pte[k]); tahminler[(ad, k)] = tah
                sat.append(dict(tekrar=tekrar, n_egitim=ntr, boyut=q, cekirdek=ad, kosul=k,
                                f1=f1_score(y[te], tah, average="macro"), dogruluk=accuracy_score(y[te], tah),
                                sure_s=sure, param=str(g.best_params_)))
            if ad == "rbf":
                gam = g.best_params_["gamma"]; gam = 1 / (q * Ptr.var()) if gam == "scale" else gam
        Q = KuantumCekirdek(q); en = None; t0 = time.time()
        for bw in BW:
            K = Q(Ptr, bw=bw)
            gq = GridSearchCV(SVC(kernel="precomputed"), {"C": C_Q}, cv=cv).fit(K, y[tr])
            if en is None or gq.best_score_ > en[0]:
                en = (gq.best_score_, bw, K, gq)
        _, bw, K, gq = en; sure = time.time() - t0
        benz = cka(K, rbf_kernel(Ptr, gamma=gam))
        for k in KOSULLAR:
            tah = gq.predict(Q(Pte[k], Ptr, bw=bw)); tahminler[("kuantum", k)] = tah
            # McNemar: kuantum ile RBF'nin ayni test orneklerindeki uyusmazliklari
            dq, dr = tah == y[te], tahminler[("rbf", k)] == y[te]
            b, c = int((dq & ~dr).sum()), int((~dq & dr).sum())
            p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
            sat.append(dict(tekrar=tekrar, n_egitim=ntr, boyut=q, cekirdek="kuantum", kosul=k,
                            f1=f1_score(y[te], tah, average="macro"), dogruluk=accuracy_score(y[te], tah),
                            sure_s=sure, param=str({"C": gq.best_params_["C"], "bw": bw}), bw=bw,
                            cka_rbf=benz, mcnemar_q_dogru_rbf_yanlis=b, mcnemar_q_yanlis_rbf_dogru=c, mcnemar_p=p))
    return sat


def regresyon(F, y, alan, tekrar, ntr):
    """Sinif ici DVR: her sinif icin ayri model, hedef = hata alan orani; taban = sinif egitim ortalamasi."""
    te_all, havuz = bolme(y, tekrar)
    sat = []
    for c in np.unique(y):
        te = te_all[y[te_all] == c]; tr = havuz[c][:ntr]
        cv = KFold(3, shuffle=True, random_state=tekrar)
        taban = mean_absolute_error(alan[te], np.full(len(te), alan[tr].mean()))
        # referans: tam oznitelik (334 boyut) + RBF
        sc = StandardScaler().fit(F["temiz"][tr])
        g = GridSearchCV(SVR(), {"C": [0.1, 1, 10], "gamma": ["scale", 1e-3], "epsilon": EPS}, cv=cv,
                         scoring="neg_mean_absolute_error").fit(sc.transform(F["temiz"][tr]), alan[tr])
        for k in KOSULLAR:
            t = g.predict(sc.transform(F[k][te]))
            sat.append(dict(tekrar=tekrar, n_egitim=ntr, boyut="tam", cekirdek="rbf", kosul=k, sinif=int(c),
                            mae=mean_absolute_error(alan[te], t), mae_taban=taban,
                            spearman=spearmanr(alan[te], t)[0] if np.std(t) > 0 else 0.0))
        for q in BOYUTLAR:
            Ptr, Pte = donustur(F["temiz"][tr], {k: F[k][te] for k in KOSULLAR}, q, tekrar)
            modeller = {}
            for ad, izg in IZGARA.items():
                g = GridSearchCV(SVR(), izg | {"epsilon": EPS}, cv=cv, scoring="neg_mean_absolute_error").fit(Ptr, alan[tr])
                modeller[ad] = (g.predict, {})
            Q = KuantumCekirdek(q); en = None
            for bw in BW:
                K = Q(Ptr, bw=bw)
                gq = GridSearchCV(SVR(kernel="precomputed"), {"C": C_Q, "epsilon": EPS}, cv=cv,
                                  scoring="neg_mean_absolute_error").fit(K, alan[tr])
                if en is None or gq.best_score_ > en[0]:
                    en = (gq.best_score_, bw, gq)
            _, bw, gq = en
            modeller["kuantum"] = (lambda X, gq=gq, bw=bw: gq.predict(Q(X, Ptr, bw=bw)), {"bw": bw})
            for ad, (tahmin, ek) in modeller.items():
                for k in KOSULLAR:
                    t = tahmin(Pte[k])
                    rho = spearmanr(alan[te], t)[0] if np.std(t) > 0 else 0.0
                    sat.append(dict(tekrar=tekrar, n_egitim=ntr, boyut=q, cekirdek=ad, kosul=k, sinif=int(c),
                                    mae=mean_absolute_error(alan[te], t), mae_taban=taban, spearman=rho, **ek))
    return sat


def is_birimi(tekrar, ntr):
    df = pd.read_csv(KOK / "data" / "neu_tablo.csv"); F = hepsi()
    y, alan = df.y.values, df.alan.values
    t0 = time.time()
    s, r = siniflandirma(F, y, tekrar, ntr), regresyon(F, y, alan, tekrar, ntr)
    print(f"tekrar {tekrar} n_egitim {ntr}: {time.time() - t0:.0f} s", flush=True)
    return s, r


if __name__ == "__main__":
    TEKRAR = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    NJ = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    hepsi()
    isler = [(t, n) for n in N_EGITIM for t in range(TEKRAR)]
    t0 = time.time()
    sonuc = Parallel(n_jobs=NJ, verbose=0)(delayed(is_birimi)(t, n) for t, n in isler)
    pd.DataFrame([x for s, _ in sonuc for x in s]).to_csv(KOK / "results" / "siniflandirma.csv", index=False)
    pd.DataFrame([x for _, r in sonuc for x in r]).to_csv(KOK / "results" / "regresyon.csv", index=False)
    print(f"bitti: {time.time() - t0:.0f} s")
