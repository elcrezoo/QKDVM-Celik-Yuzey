"""D5: kubit sayısı taraması. Tüm veri (1.799 görüntü), D2 ile aynı 2×5 katlı çapraz doğrulama.

Her kat ve her q ∈ KUBITLER için: PCA-q girdisinde RBF-SVM ve ZZ (2 katman, tam dolanıklık) kuantum sadakat çekirdekli SVM.
Bant genişliği b ve C iç 3 katlı CV ile seçilir (D3 ile aynı ızgara). Test: temiz ve bozulmuş koşullar.
Amaç: PCA sıkıştırmasından kaynaklanan kaybın kubit sayısı arttıkça nasıl kapandığını ve kuantum ile RBF arasındaki farkın
kubit sayısıyla nasıl değiştiğini ölçmek.
Çıktı: results/kubit_taramasi.csv
Kullanım: python src/kubit_taramasi.py [kubitler, ör. 4,6,8,10,12,14,16] [paralel kat sayısı]
"""
import sys
import time
import warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent))
from deney import BW, C_Q, IZGARA, donustur  # noqa: E402
from kuantum_iyilestirme import durumlar  # noqa: E402
from ozellik import hepsi  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
KUBITLER = [int(k) for k in sys.argv[1].split(",")] if len(sys.argv) > 1 else [4, 6, 8, 10, 12, 14, 16]
ISLER = int(sys.argv[2]) if len(sys.argv) > 2 else 2
TEST_KOS = ["temiz", "gurultu5", "gurultu10", "bulanik1"]
CIKTI = KOK / "results" / "kubit_taramasi.csv"


HARITA = sys.argv[3] if len(sys.argv) > 3 else "zz2"
if HARITA != "zz2":
    CIKTI = KOK / "results" / f"kubit_taramasi_{HARITA}.csv"


def durum_blok(X, q, bw, blok=256):
    """Bellek için blok blok durum vektörü (complex64)."""
    return np.concatenate([durumlar(X[i:i + blok], q, HARITA, bw).astype(np.complex64) for i in range(0, len(X), blok)])


def sadakat_blok(S1, S2, blok=512):
    return np.concatenate([np.abs(S1[i:i + blok] @ S2.conj().T) ** 2 for i in range(0, len(S1), blok)]).astype(np.float64)


def kat_isi(kat, tr, te, q):
    df = pd.read_csv(KOK / "data" / "neu_tablo.csv"); F = hepsi(); y = df.y.values
    cv = StratifiedKFold(3, shuffle=True, random_state=kat); sat = []
    Ptr, Pte = donustur(F["temiz"][tr], {k: F[k][te] for k in TEST_KOS}, q, kat)
    t0 = time.time(); g = GridSearchCV(SVC(), IZGARA["rbf"], cv=cv).fit(Ptr, y[tr]); s_rbf = time.time() - t0
    for k in TEST_KOS:
        sat.append(dict(kat=kat, kubit=q, model="RBF", kosul=k, f1=f1_score(y[te], g.predict(Pte[k]), average="macro"), sure_s=s_rbf))
    t0 = time.time(); en = None
    for bw in BW:
        S = durum_blok(Ptr, q, bw); K = sadakat_blok(S, S)
        gq = GridSearchCV(SVC(kernel="precomputed"), {"C": C_Q}, cv=cv).fit(K, y[tr])
        if en is None or gq.best_score_ > en[0]:
            en = (gq.best_score_, bw, gq.best_params_["C"])
        del S, K
    _, bw, C = en
    Str = durum_blok(Ptr, q, bw); m = SVC(kernel="precomputed", C=C).fit(sadakat_blok(Str, Str), y[tr]); s_q = time.time() - t0
    for k in TEST_KOS:
        t = m.predict(sadakat_blok(durum_blok(Pte[k], q, bw), Str))
        sat.append(dict(kat=kat, kubit=q, model="ZZ", kosul=k, f1=f1_score(y[te], t, average="macro"), sure_s=s_q, bw=bw, C=C))
    print(f"kubit {q} kat {kat}: RBF {sat[0]['f1']:.3f}  ZZ {sat[len(TEST_KOS)]['f1']:.3f}  ({s_q:.0f} s)", flush=True)
    return sat


if __name__ == "__main__":
    df = pd.read_csv(KOK / "data" / "neu_tablo.csv"); hepsi()
    katlar = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=0).split(df, df.y))
    eski = pd.read_csv(CIKTI) if CIKTI.exists() else pd.DataFrame()
    for q in KUBITLER:
        if len(eski) and (eski.kubit == q).any():
            print("atlandı", q); continue
        isler = 1 if q >= 14 else ISLER
        r = Parallel(n_jobs=isler)(delayed(kat_isi)(i, tr, te, q) for i, (tr, te) in enumerate(katlar))
        eski = pd.concat([eski, pd.DataFrame([s for x in r for s in x])], ignore_index=True); eski.to_csv(CIKTI, index=False)
    print(eski[eski.kosul == "temiz"].groupby(["kubit", "model"]).f1.agg(["mean", "std"]).round(3))
