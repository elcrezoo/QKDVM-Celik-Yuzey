"""D4: donanım gürültüsünün kuantum çekirdeğe etkisi (IBM gürültü modelli simülasyon).

Küçük alt küme: sınıf başına N_EG eğitim ve 10 test görüntüsü (varsayılan 10 + 10, 120 görüntü), PCA-8, 8 kubit.
Çekirdek değeri compute-uncompute devresiyle hesaplanır: U(x) ardından U(x')† uygulanır, |0…0⟩ ölçülme olasılığı K(x, x')'dir.
Devre, IBM Kingston (Heron r2) sahte cihazının en düşük hatalı 8 kubitlik doğrusal yoluna transpile edilir; Aer yoğunluk
matrisi simülatörü cihazın kalibrasyon verisinden kurulan gürültü modeliyle (kapı hataları, T1/T2, okuma hatası) 4.000 ölçüm yapar.

İki öznitelik haritası:
  full   : raporun modeli (ZZ, 2 katman, tam dolanıklık; 28 kubit çifti, doğrusal donanımda takas kapıları gerekir)
  linear : donanıma uygun ZZ (2 katman, yalnız komşu kubit çiftleri; takas gerekmez)
Her harita için üç çekirdek: ideal (kesin durum vektörü), shots (yalnız 4.000 ölçüm örneklemesi), gurultu (cihaz modeli).
Hiperparametreler (b, C) ideal çekirdekte iç CV ile seçilir ve gürültülü çekirdeklerde aynen kullanılır.
Çıktı: results/donanim_gurultusu.csv, results/donanim_cekirdek_ornek.npz
Kullanım: python src/donanim_gurultusu.py [tekrar] [N_EG] [iş sayısı]
"""
import sys
import time
import warnings

warnings.filterwarnings("ignore")
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).parent))
from deney import BW, C_Q, donustur  # noqa: E402
from ozellik import hepsi  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
Q, SHOTS = 8, 4000
N_TE = int(sys.argv[4]) if len(sys.argv) > 4 else 10
TEKRAR = int(sys.argv[1]) if len(sys.argv) > 1 else 5
N_EG = int(sys.argv[2]) if len(sys.argv) > 2 else 10
ISLER = int(sys.argv[3]) if len(sys.argv) > 3 else 16
HARITALAR = ["full", "linear"]


def cihaz():
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    return FakeKingston()


def en_iyi_yol(be):
    """İki kubit kapı ve okuma hatası toplamı en düşük 8 kubitlik doğrusal yol."""
    t = be.target; G = nx.Graph(list(be.coupling_map.get_edges())); en = None
    for s in G.nodes:
        for yol in nx.single_source_shortest_path(G, s, cutoff=Q - 1).values():
            if len(yol) == Q:
                e = sum(t["cz"][(yol[i], yol[i + 1])].error for i in range(Q - 1)) + sum(t["measure"][(q,)].error for q in yol)
                if en is None or e < en[0]:
                    en = (e, yol)
    return en[1]


def harita(ent):
    return zz_feature_map(Q, reps=2, entanglement=ent)


def sablon(be, yol, ent):
    a, b = ParameterVector("a", Q), ParameterVector("b", Q); fm = harita(ent)
    qc = QuantumCircuit(Q); qc.compose(fm.assign_parameters(a), inplace=True)
    qc.compose(fm.assign_parameters(b).inverse(), inplace=True); qc.measure_all()
    alt = CouplingMap([(x, y) for x, y in be.coupling_map.get_edges() if x in yol and y in yol])
    return transpile(qc, backend=be, coupling_map=alt, initial_layout=yol, optimization_level=1, seed_transpiler=0), a, b


def durumlar(X, ent, bw):
    fm = harita(ent)
    return np.array([Statevector(fm.assign_parameters(x * bw * np.pi)).data for x in X])


def ideal(S1, S2):
    return np.abs(S1.conj() @ S2.T) ** 2


def _parca(tqc, a, b, A, B):
    """Bir grup (x, x') çifti için gürültülü P(0…0). Her süreç kendi simülatörünü kurar."""
    from qiskit_aer import AerSimulator
    sim = AerSimulator.from_backend(cihaz(), method="density_matrix", max_parallel_threads=1)
    binds = {p: A[:, k].tolist() for k, p in enumerate(a)} | {p: B[:, k].tolist() for k, p in enumerate(b)}
    r = sim.run([tqc], parameter_binds=[binds], shots=SHOTS, seed_simulator=0).result()
    return [r.get_counts(n).get("0" * Q, 0) / SHOTS for n in range(len(A))]


def gurultulu(tqc, a, b, X1, X2, bw, simetrik):
    ciftler = [(i, j) for i in range(len(X1)) for j in (range(i + 1, len(X2)) if simetrik else range(len(X2)))]
    A = np.array([X1[i] for i, _ in ciftler]) * bw * np.pi; B = np.array([X2[j] for _, j in ciftler]) * bw * np.pi
    bol = np.array_split(np.arange(len(ciftler)), ISLER * 2)
    out = Parallel(n_jobs=ISLER)(delayed(_parca)(tqc, a, b, A[i], B[i]) for i in bol if len(i))
    v = np.concatenate(out)
    K = np.eye(len(X1)) if simetrik else np.zeros((len(X1), len(X2)))
    for (i, j), p in zip(ciftler, v):
        K[i, j] = p
        if simetrik:
            K[j, i] = p
    return K, len(ciftler)


def skor(Ktr, Kte, ytr, yte, C):
    w, V = np.linalg.eigh((Ktr + Ktr.T) / 2); Kp = (V * np.clip(w, 0, None)) @ V.T   # PSD'ye izdüşüm
    return f1_score(yte, SVC(kernel="precomputed", C=C).fit(Kp, ytr).predict(Kte), average="macro")


def main():
    df = pd.read_csv(KOK / "data" / "neu_tablo.csv"); F = hepsi(); y = df.y.values
    be = cihaz(); yol = en_iyi_yol(be)
    sab = {e: sablon(be, yol, e) for e in HARITALAR}
    bilgi = {e: dict(derinlik=sab[e][0].depth(), cz=sab[e][0].count_ops().get("cz", 0)) for e in HARITALAR}
    print("yol", yol, bilgi, flush=True)
    satirlar, ornek = [], {}
    for t in range(TEKRAR):
        rng = np.random.default_rng(1000 + t); tr, te = [], []
        for c in range(6):
            idx = rng.permutation(np.where(y == c)[0]); tr.append(idx[:N_EG]); te.append(idx[N_EG:N_EG + N_TE])
        tr, te = np.concatenate(tr), np.concatenate(te)
        Ptr, Pte = donustur(F["temiz"][tr], {"t": F["temiz"][te]}, Q, t); Pte = Pte["t"]; ytr, yte = y[tr], y[te]
        cv = StratifiedKFold(3, shuffle=True, random_state=t)
        rbf = GridSearchCV(SVC(), {"C": [1, 10, 100, 1000], "gamma": ["scale", 0.1, 0.3, 1, 3]}, cv=cv).fit(Ptr, ytr)
        f_rbf = f1_score(yte, rbf.predict(Pte), average="macro")
        for e in HARITALAR:
            en = (-1, None, None)
            for bw in BW:
                S = durumlar(Ptr, e, bw)
                g = GridSearchCV(SVC(kernel="precomputed"), {"C": C_Q}, cv=cv).fit(ideal(S, S), ytr)
                if g.best_score_ > en[0]:
                    en = (g.best_score_, bw, g.best_params_["C"])
            _, bw, C = en
            Str, Ste = durumlar(Ptr, e, bw), durumlar(Pte, e, bw)
            Ki_tr, Ki_te = ideal(Str, Str), ideal(Ste, Str)
            Ks_tr = rng.binomial(SHOTS, np.clip(Ki_tr, 0, 1)) / SHOTS
            Ks_tr = np.triu(Ks_tr, 1) + np.triu(Ks_tr, 1).T + np.eye(len(Ks_tr)); Ks_te = rng.binomial(SHOTS, np.clip(Ki_te, 0, 1)) / SHOTS
            t1 = time.time(); tqc, a, b = sab[e]
            Kn_tr, n1 = gurultulu(tqc, a, b, Ptr, Ptr, bw, True); Kn_te, n2 = gurultulu(tqc, a, b, Pte, Ptr, bw, False)
            iu = np.triu_indices(len(Ptr), 1)
            sat = dict(tekrar=t, harita=e, n_egitim=N_EG, bw=bw, C=C, cz=bilgi[e]["cz"], derinlik=bilgi[e]["derinlik"],
                       devre=n1 + n2, sure_s=round(time.time() - t1, 1),
                       f1_ideal=skor(Ki_tr, Ki_te, ytr, yte, C), f1_shots=skor(Ks_tr, Ks_te, ytr, yte, C),
                       f1_gurultu=skor(Kn_tr, Kn_te, ytr, yte, C), f1_rbf=f_rbf,
                       K_ideal_ort=Ki_tr[iu].mean(), K_gurultu_ort=Kn_tr[iu].mean(),
                       K_mae=np.abs(Kn_tr[iu] - Ki_tr[iu]).mean(), K_kor=np.corrcoef(Kn_tr[iu], Ki_tr[iu])[0, 1])
            satirlar.append(sat); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in sat.items()}, flush=True)
            if t == 0:
                ornek |= {f"{e}_ideal": Ki_tr, f"{e}_gurultu": Kn_tr}
        pd.DataFrame(satirlar).to_csv(KOK / "results" / "donanim_gurultusu.csv", index=False)
    np.savez_compressed(KOK / "results" / "donanim_cekirdek_ornek.npz", y=ytr, **ornek)
    d = pd.DataFrame(satirlar)
    print(d.groupby("harita")[["f1_ideal", "f1_shots", "f1_gurultu", "f1_rbf", "K_mae", "K_kor", "cz"]].mean().round(3))


if __name__ == "__main__":
    main()
