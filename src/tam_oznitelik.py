"""Ek deney: dogrusal ve polinom cekirdekler 334 oznitelikle (PCA yok).

RBF-334 referansiyla ayni katlar (D2: 2x5) ve ayni tekrarlar (D1), ayni StandardScaler, ayni ic 3 katli CV.
Izgaralar deney.py'deki IZGARA (C ve derece, PCA'li deneylerle ayni). RBF-334 yeniden uretilip kayitli sonucla karsilastirilir.
Cikti: results/tam_oznitelik.csv
"""
import os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
sys.path.insert(0, str(Path(__file__).parent))
from deney import IZGARA, N_EGITIM, bolme
from ozellik import KOSULLAR
KOK = Path(__file__).resolve().parents[1]
IZG = {"rbf": {"C": [1, 10, 100], "gamma": ["scale", 1e-3, 1e-2]}, "dogrusal": IZGARA["dogrusal"], "polinom": IZGARA["polinom"]}


def is_(deney, no, n, tr, te, ad, y):
    F = np.load(KOK / "results" / "ozellikler.npz"); cv = StratifiedKFold(3, shuffle=True, random_state=no)
    sc = StandardScaler().fit(F["temiz"][tr]); t0 = time.time()
    g = GridSearchCV(SVC(), IZG[ad], cv=cv).fit(sc.transform(F["temiz"][tr]), y[tr]); sure = time.time() - t0; o = []
    for k in KOSULLAR:
        t = g.predict(sc.transform(F[k][te]))
        s = f1_score(y[te], t, average=None)
        o.append(dict(deney=deney, no=no, n_egitim=n, cekirdek=ad, kosul=k, f1=f1_score(y[te], t, average="macro"), dogruluk=accuracy_score(y[te], t),
                      sure_s=sure, param=str(g.best_params_), **{f"f1_s{i}": x for i, x in enumerate(s)}))
    return o


if __name__ == "__main__":
    y = pd.read_csv(KOK / "data" / "neu_tablo.csv").y.values; isler = []
    for i, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0).split(y, y)):
        isler += [("D2", i, len(tr), tr, te, a, y) for a in IZG]
    for r in range(10):
        te, h = bolme(y, r)
        isler += [("D1", r, n, np.concatenate([x[:n] for x in h]), te, a, y) for n in N_EGITIM for a in IZG]
    out = Parallel(n_jobs=4)(delayed(is_)(*x) for x in isler)
    pd.DataFrame([z for o in out for z in o]).to_csv(KOK / "results" / "tam_oznitelik.csv", index=False); print("bitti", len(isler))
