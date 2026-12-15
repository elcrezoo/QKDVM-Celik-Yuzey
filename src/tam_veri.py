"""Tam veri deneyi: 1.799 goruntunun tamami, 2 x 5 katli tabakali capraz dogrulama (10 kat).

Her katta ~1.439 egitim / ~360 test. Siniflandirma (4 cekirdek, PCA 4 ve 8, + tam oznitelik RBF referansi)
ve sinif ici DVR (her sinifin tum ornekleriyle ayni katlar) temiz + bozulmus testte degerlendirilir.
Cikti: results/tam_siniflandirma.csv, results/tam_regresyon.csv
"""
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest, spearmanr
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import GridSearchCV, KFold, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

sys.path.insert(0, str(Path(__file__).parent))
from deney import BOYUTLAR, BW, C_Q, EPS, IZGARA, KuantumCekirdek, cka, donustur  # noqa: E402
from ozellik import KOSULLAR, hepsi  # noqa: E402

KOK = Path(__file__).resolve().parents[1]


def kat_isi(kat, tr, te):
    df = pd.read_csv(KOK / "data" / "neu_tablo.csv"); F = hepsi(); y = df.y.values; alan = df.alan.values
    cv = StratifiedKFold(3, shuffle=True, random_state=kat); s_ = []; r_ = []
    sc = StandardScaler().fit(F["temiz"][tr])
    g = GridSearchCV(SVC(), {"C": [1, 10, 100], "gamma": ["scale", 1e-3, 1e-2]}, cv=cv).fit(sc.transform(F["temiz"][tr]), y[tr])
    for k in KOSULLAR:
        t = g.predict(sc.transform(F[k][te]))
        s_.append(dict(kat=kat, boyut="tam", cekirdek="rbf", kosul=k, f1=f1_score(y[te], t, average="macro"), dogruluk=accuracy_score(y[te], t)))
    for q in BOYUTLAR:
        Ptr, Pte = donustur(F["temiz"][tr], {k: F[k][te] for k in KOSULLAR}, q, kat); tah = {}
        for ad, izg in IZGARA.items():
            g = GridSearchCV(SVC(), izg, cv=cv).fit(Ptr, y[tr])
            if ad == "rbf":
                gam = g.best_params_["gamma"]; gam = 1 / (q * Ptr.var()) if gam == "scale" else gam
            for k in KOSULLAR:
                t = g.predict(Pte[k]); tah[(ad, k)] = t
                s_.append(dict(kat=kat, boyut=q, cekirdek=ad, kosul=k, f1=f1_score(y[te], t, average="macro"), dogruluk=accuracy_score(y[te], t)))
        Q = KuantumCekirdek(q); en = None
        for bw in BW:
            K = Q(Ptr, bw=bw); gq = GridSearchCV(SVC(kernel="precomputed"), {"C": C_Q}, cv=cv).fit(K, y[tr])
            if en is None or gq.best_score_ > en[0]:
                en = (gq.best_score_, bw, K, gq)
        _, bw, K, gq = en; benz = cka(K, rbf_kernel(Ptr, gamma=gam))
        for k in KOSULLAR:
            t = gq.predict(Q(Pte[k], Ptr, bw=bw)); dq, dr = t == y[te], tah[("rbf", k)] == y[te]
            b, c = int((dq & ~dr).sum()), int((~dq & dr).sum())
            s_.append(dict(kat=kat, boyut=q, cekirdek="kuantum", kosul=k, f1=f1_score(y[te], t, average="macro"),
                           dogruluk=accuracy_score(y[te], t), bw=bw, cka_rbf=benz, b=b, c=c))
    # sinif ici DVR: ayni kat bolmesinin sinif alt kumeleri
    for cl in np.unique(y):
        trc, tec = tr[y[tr] == cl], te[y[te] == cl]; cvr = KFold(3, shuffle=True, random_state=kat)
        taban = mean_absolute_error(alan[tec], np.full(len(tec), alan[trc].mean()))
        for q in BOYUTLAR:
            Ptr, Pte = donustur(F["temiz"][trc], {k: F[k][tec] for k in KOSULLAR}, q, kat); mod = {}
            for ad in ["rbf"]:
                g = GridSearchCV(SVR(), IZGARA[ad] | {"epsilon": EPS}, cv=cvr, scoring="neg_mean_absolute_error").fit(Ptr, alan[trc]); mod[ad] = g.predict
            Q = KuantumCekirdek(q); en = None
            for bw in BW:
                gq = GridSearchCV(SVR(kernel="precomputed"), {"C": C_Q, "epsilon": EPS}, cv=cvr,
                                  scoring="neg_mean_absolute_error").fit(Q(Ptr, bw=bw), alan[trc])
                if en is None or gq.best_score_ > en[0]:
                    en = (gq.best_score_, bw, gq)
            _, bw, gq = en; mod["kuantum"] = lambda X, gq=gq, bw=bw, Q=Q, Ptr=Ptr: gq.predict(Q(X, Ptr, bw=bw))
            for ad, f in mod.items():
                for k in ["temiz"]:
                    t = f(Pte[k])
                    r_.append(dict(kat=kat, sinif=int(cl), boyut=q, cekirdek=ad, kosul=k, mae=mean_absolute_error(alan[tec], t),
                                   mae_taban=taban, spearman=spearmanr(alan[tec], t)[0] if np.std(t) > 0 else 0.0))
    print("kat", kat, flush=True)
    return s_, r_


if __name__ == "__main__":
    df = pd.read_csv(KOK / "data" / "neu_tablo.csv"); hepsi()
    katlar = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0).split(df, df.y))
    out = Parallel(n_jobs=10)(delayed(kat_isi)(i, tr, te) for i, (tr, te) in enumerate(katlar))
    pd.DataFrame([x for s, _ in out for x in s]).to_csv(KOK / "results" / "tam_siniflandirma.csv", index=False)
    pd.DataFrame([x for _, r in out for x in r]).to_csv(KOK / "results" / "tam_regresyon.csv", index=False)
    print("bitti")
