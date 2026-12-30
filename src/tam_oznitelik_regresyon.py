"""Ek deney: sinif ici SVR, 334 oznitelikle (PCA yok), dogrusal/polinom/RBF.

Bolmeler, StandardScaler, ic 3 katli CV ve RBF izgarasi deney.py ve tam_veri.py ile aynidir.
Dogrusal ve polinom izgaralari PCA'li deneylerle aynidir. Cikti: results/tam_oznitelik_regresyon.csv
"""
import os, sys, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
sys.path.insert(0, str(Path(__file__).parent))
from deney import EPS, IZGARA, N_EGITIM, bolme
from ozellik import KOSULLAR
KOK = Path(__file__).resolve().parents[1]
IZG = {"rbf": {"C": [0.1, 1, 10], "gamma": ["scale", 1e-3]}, "dogrusal": IZGARA["dogrusal"], "polinom": IZGARA["polinom"]}


def is_(deney, no, n, c, tr, te, ad, alan):
    F = np.load(KOK / "results" / "ozellikler.npz"); sc = StandardScaler().fit(F["temiz"][tr])
    g = GridSearchCV(SVR(), IZG[ad] | {"epsilon": EPS}, cv=KFold(3, shuffle=True, random_state=no),
                     scoring="neg_mean_absolute_error").fit(sc.transform(F["temiz"][tr]), alan[tr])
    taban = mean_absolute_error(alan[te], np.full(len(te), alan[tr].mean())); o = []
    for k in KOSULLAR:
        t = g.predict(sc.transform(F[k][te]))
        o.append(dict(deney=deney, no=no, n_egitim=n, sinif=int(c), cekirdek=ad, kosul=k, mae=mean_absolute_error(alan[te], t),
                      mae_taban=taban, spearman=spearmanr(alan[te], t)[0] if np.std(t) > 0 else 0.0, param=str(g.best_params_)))
    return o


if __name__ == "__main__":
    df = pd.read_csv(KOK / "data" / "neu_tablo.csv"); y, alan = df.y.values, df.alan.values; isler = []
    for i, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0).split(y, y)):
        isler += [("D2", i, 0, c, tr[y[tr] == c], te[y[te] == c], a, alan) for c in np.unique(y) for a in IZG]
    for r in range(10):
        te, h = bolme(y, r)
        isler += [("D1", r, n, c, h[c][:n], te[y[te] == c], a, alan) for n in N_EGITIM for c in np.unique(y) for a in IZG]
    out = Parallel(n_jobs=4)(delayed(is_)(*x) for x in isler)
    pd.DataFrame([z for o in out for z in o]).to_csv(KOK / "results" / "tam_oznitelik_regresyon.csv", index=False); print("bitti", len(isler))
