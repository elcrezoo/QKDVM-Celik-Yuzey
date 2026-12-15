"""Sonuc tablolari, istatistik testleri (Wilcoxon, McNemar, Holm) ve sekiller.

Girdi: results/siniflandirma.csv, results/regresyon.csv
Cikti: results/tablolar/*.csv, results/ozet.json, figures/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

KOK = Path(__file__).resolve().parents[1]
R, FIG, TAB = KOK / "results", KOK / "figures", KOK / "results" / "tablolar"
FIG.mkdir(exist_ok=True); TAB.mkdir(exist_ok=True)

# sabit sira: kuantum odakta (mavi), sonra klasik cekirdekler
RENK = {"kuantum": "#257de0", "rbf": "#f47230", "polinom": "#00b894", "dogrusal": "#f2a600"}
ISARET = {"kuantum": "o", "rbf": "s", "polinom": "^", "dogrusal": "D"}
AD = {"kuantum": "Kuantum ZZ", "rbf": "RBF", "polinom": "Polinom", "dogrusal": "Doğrusal"}
KLASIK = ["rbf", "polinom", "dogrusal"]
GURULTU = ["temiz", "gurultu5", "gurultu10", "gurultu20", "gurultu30"]
BULANIK = ["temiz", "bulanik0.5", "bulanik1", "bulanik1.5", "bulanik2"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.edgecolor": "#888888", "text.color": "#191919", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "lines.linewidth": 2})


def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); out = np.empty(n); m = 0
    for i, j in enumerate(o):
        m = max(m, min(1, (n - i) * p[j])); out[j] = m
    return out


def wil(a, b, alt="two-sided"):
    d = np.asarray(a) - np.asarray(b)
    return 1.0 if np.allclose(d, 0) else wilcoxon(a, b, alternative=alt, zero_method="zsplit").pvalue


s = pd.read_csv(R / "siniflandirma.csv")
r = pd.read_csv(R / "regresyon.csv")
s["boyut"] = s.boyut.astype(str); r["boyut"] = r.boyut.astype(str)
ozet = {}

# ---------- 1. Siniflandirma: ortalama +- ss tablosu ----------
tab = (s.groupby(["boyut", "n_egitim", "kosul", "cekirdek"]).f1.agg(["mean", "std"]).round(3)
       .reset_index())
tab.to_csv(TAB / "siniflandirma_f1_ozet.csv", index=False)
temiz = tab[tab.kosul == "temiz"].copy()
temiz["deger"] = temiz["mean"].map("{:.3f}".format) + " ± " + temiz["std"].map("{:.3f}".format)
temiz.pivot_table(index=["boyut", "cekirdek"], columns="n_egitim", values="deger", aggfunc="first") \
     .to_csv(TAB / "tablo1_temiz_f1.csv")

# ---------- 2. Wilcoxon: kuantum - klasik (10 tekrar, eslestirilmis) + Holm ----------
sat = []
for (q, n, k), g in s[s.boyut != "tam"].groupby(["boyut", "n_egitim", "kosul"]):
    w = g.pivot(index="tekrar", columns="cekirdek", values="f1")
    for c in KLASIK:
        sat.append(dict(boyut=q, n_egitim=n, kosul=k, karsi=c, fark_ort=(w.kuantum - w[c]).mean(),
                        kuantum_kazanir=int((w.kuantum > w[c]).sum()), p=wil(w.kuantum, w[c])))
wt = pd.DataFrame(sat); wt["p_holm"] = holm(wt.p); wt = wt.round(4)
wt.to_csv(TAB / "wilcoxon_siniflandirma.csv", index=False)
ozet["wilcoxon_sinif"] = dict(test_sayisi=len(wt), p_ham_lt_05=int((wt.p < .05).sum()),
                             p_holm_lt_05=int((wt.p_holm < .05).sum()),
                             holm_anlamli=wt[wt.p_holm < .05][["boyut", "n_egitim", "kosul", "karsi", "fark_ort"]].to_dict("records"))

# ---------- 3. McNemar: kuantum vs RBF (tekrar basina + birlesik) ----------
q = s[s.cekirdek == "kuantum"].copy()
mc = q.groupby(["boyut", "n_egitim", "kosul"]).agg(
    b=("mcnemar_q_dogru_rbf_yanlis", "sum"), c=("mcnemar_q_yanlis_rbf_dogru", "sum"),
    tekrar_p_lt_05=("mcnemar_p", lambda x: int((x < .05).sum()))).reset_index()
mc["p_birlesik"] = [binomtest(int(b), int(b + c), .5).pvalue if b + c else 1 for b, c in zip(mc.b, mc.c)]
mc["p_holm"] = holm(mc.p_birlesik); mc = mc.round(4)
mc.to_csv(TAB / "mcnemar_kuantum_rbf.csv", index=False)
ozet["mcnemar"] = dict(test_sayisi=len(mc), holm_anlamli=mc[mc.p_holm < .05][["boyut", "n_egitim", "kosul", "b", "c"]].to_dict("records"),
                       tekrar_duzeyinde_anlamli=f"{int(mc.tekrar_p_lt_05.sum())} / {len(q)}")

# ---------- 4. Dayaniklilik: temizden goreli dusus ----------
p0 = s[s.kosul == "temiz"].set_index(["tekrar", "n_egitim", "boyut", "cekirdek"]).f1
s["dusus"] = 1 - s.f1 / s.set_index(["tekrar", "n_egitim", "boyut", "cekirdek"]).index.map(p0).values
dus = s.groupby(["boyut", "n_egitim", "kosul", "cekirdek"]).dusus.mean().round(3).reset_index()
dus.to_csv(TAB / "goreli_dusus.csv", index=False)
sat = []
for (qq, n, k), g in s[(s.boyut != "tam") & (s.kosul != "temiz")].groupby(["boyut", "n_egitim", "kosul"]):
    w = g.pivot(index="tekrar", columns="cekirdek", values="dusus")
    sat.append(dict(boyut=qq, n_egitim=n, kosul=k, kuantum=w.kuantum.mean(), rbf=w.rbf.mean(),
                    p=wil(w.kuantum, w.rbf)))
dw = pd.DataFrame(sat); dw["p_holm"] = holm(dw.p); dw.round(4).to_csv(TAB / "wilcoxon_dusus_kuantum_rbf.csv", index=False)
ozet["dusus_kuantum_daha_az"] = f"{int((dw.kuantum < dw.rbf).sum())} / {len(dw)} kosulda"
ozet["dusus_holm_anlamli"] = int((dw.p_holm < .05).sum())

# ---------- 5. Kuantum cekirdek: bant genisligi ve RBF benzerligi (CKA) ----------
kq = q[q.kosul == "temiz"]
ozet["cka"] = kq.groupby(["boyut", "n_egitim"]).cka_rbf.agg(["mean", "std"]).round(3).reset_index().to_dict("records")
ozet["bw_dagilimi"] = kq.groupby("boyut").bw.value_counts().sort_index().to_dict()
ozet["bw_dagilimi"] = {f"{a}|{b}": int(v) for (a, b), v in ozet["bw_dagilimi"].items()}
ozet["egitim_suresi_s"] = s[s.kosul == "temiz"].groupby(["boyut", "cekirdek"]).sure_s.mean().round(2).dropna().to_dict()
ozet["egitim_suresi_s"] = {f"{a}|{b}": v for (a, b), v in ozet["egitim_suresi_s"].items()}

# ---------- 6. Regresyon (sinif ici DVR) ----------
rr = r.groupby(["tekrar", "n_egitim", "boyut", "cekirdek", "kosul"])[["mae", "mae_taban", "spearman"]].mean().reset_index()
rr["iyilesme"] = 1 - rr.mae / rr.mae_taban
rt = rr.groupby(["boyut", "n_egitim", "kosul", "cekirdek"])[["mae", "mae_taban", "iyilesme", "spearman"]].agg(["mean", "std"]).round(4)
rt.to_csv(TAB / "regresyon_ozet.csv")
sat = []
for (qq, n, k), g in rr[rr.boyut != "tam"].groupby(["boyut", "n_egitim", "kosul"]):
    w = g.pivot(index="tekrar", columns="cekirdek", values="mae"); tb = g.groupby("tekrar").mae_taban.first()
    sat.append(dict(boyut=qq, n_egitim=n, kosul=k, mae_taban=tb.mean(), mae_kuantum=w.kuantum.mean(), mae_rbf=w.rbf.mean(),
                    p_kuantum_lt_taban=wil(w.kuantum, tb, "less"), p_rbf_lt_taban=wil(w.rbf, tb, "less"),
                    p_kuantum_vs_rbf=wil(w.kuantum, w.rbf)))
rw = pd.DataFrame(sat)
for c in ["p_kuantum_lt_taban", "p_rbf_lt_taban", "p_kuantum_vs_rbf"]:
    rw[c + "_holm"] = holm(rw[c])
rw.round(4).to_csv(TAB / "wilcoxon_regresyon.csv", index=False)
ozet["regresyon_temiz"] = rw[rw.kosul == "temiz"].round(4).to_dict("records")
rs = r[r.kosul == "temiz"].groupby(["n_egitim", "sinif", "cekirdek", "boyut"])[["mae", "mae_taban", "spearman"]].mean().round(3)
rs.to_csv(TAB / "regresyon_sinif_bazinda_temiz.csv")
json.dump(ozet, open(R / "ozet.json", "w", encoding="utf8"), ensure_ascii=False, indent=1, default=str)


# ---------- Sekiller ----------
def cekirdek_cizgi(ax, d, x, yk, cekirdekler=("dogrusal", "polinom", "rbf", "kuantum"), xs=None):
    for c in cekirdekler:
        g = d[d.cekirdek == c].groupby(x)[yk].agg(["mean", "std"])
        if xs is not None:
            g = g.reindex(xs)
        xv = np.arange(len(g)) if xs is not None else g.index.values
        ax.plot(xv, g["mean"], color=RENK[c], marker=ISARET[c], ms=6, label=AD[c],
                markeredgecolor="white", markeredgewidth=1, zorder=3 if c == "kuantum" else 2)
        ax.fill_between(xv, g["mean"] - g["std"], g["mean"] + g["std"], color=RENK[c], alpha=0.12, lw=0)


# Sekil 1: ogrenme egrisi (temiz)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, qq in zip(axs, ["4", "8"]):
    d = s[(s.boyut == qq) & (s.kosul == "temiz")]
    cekirdek_cizgi(ax, d, "n_egitim", "f1")
    ref = s[(s.boyut == "tam") & (s.kosul == "temiz")].groupby("n_egitim").f1.mean()
    ax.plot(ref.index, ref.values, color="#888888", ls="--", lw=1.5, label="RBF, tam öznitelik (334-B)")
    ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels([10, 20, 50, 100])
    ax.set_title(f"PCA {qq} boyut", loc="left", fontsize=10); ax.set_xlabel("Sınıf başına eğitim görüntüsü")
axs[0].set_ylabel("Makro-F1 (temiz test)")
axs[1].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "sekil1_ogrenme_egrisi.png", dpi=200); plt.close(fig)

# Sekil 2: bozulma seviyesi (n=100 ve n=20, PCA 8)
fig, axs = plt.subplots(2, 2, figsize=(9, 6.4), sharey="row")
for i, n in enumerate([20, 100]):
    for j, (liste, baslik, etik) in enumerate([(GURULTU, "Gauss gürültüsü", ["0", "5", "10", "20", "30"]),
                                               (BULANIK, "Gauss bulanıklığı", ["0", "0,5", "1", "1,5", "2"])]):
        ax = axs[i, j]; d = s[(s.boyut == "8") & (s.n_egitim == n) & s.kosul.isin(liste)]
        cekirdek_cizgi(ax, d, "kosul", "f1", xs=liste)
        ax.set_xticks(range(5)); ax.set_xticklabels(etik)
        ax.set_title(f"{baslik}, sınıf başına {n} eğitim", loc="left", fontsize=10)
        ax.set_xlabel("σ (gri düzey, 0–255)" if j == 0 else "σ (piksel)")
    axs[i, 0].set_ylabel("Makro-F1")
axs[0, 1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "sekil2_bozulma.png", dpi=200); plt.close(fig)

# Sekil 3: regresyon iyilesmesi (taban: sinif ortalamasi)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for ax, qq in zip(axs, ["4", "8"]):
    d = rr[(rr.boyut == qq) & (rr.kosul == "temiz")].copy(); d["iyilesme"] *= 100
    cekirdek_cizgi(ax, d, "n_egitim", "iyilesme")
    ref = rr[(rr.boyut == "tam") & (rr.kosul == "temiz")].groupby("n_egitim").iyilesme.mean() * 100
    ax.plot(ref.index, ref.values, color="#888888", ls="--", lw=1.5, label="RBF, tam öznitelik (334-B)")
    ax.axhline(0, color="#191919", lw=1)
    ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels([10, 20, 50, 100])
    ax.set_title(f"PCA {qq} boyut", loc="left", fontsize=10); ax.set_xlabel("Sınıf başına eğitim görüntüsü")
axs[0].set_ylabel("Sınıf ortalamasına göre\nMAE iyileşmesi (%)")
axs[1].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "sekil3_regresyon.png", dpi=200); plt.close(fig)

# Sekil 4: kuantum-RBF cekirdek benzerligi (CKA)
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for qq, ls in [("4", "-"), ("8", "--")]:
    g = kq[kq.boyut == qq].groupby("n_egitim").cka_rbf.agg(["mean", "std"])
    ax.errorbar(g.index, g["mean"], g["std"], color=RENK["kuantum"], ls=ls, marker="o", ms=6, capsize=3, label=f"PCA {qq}")
ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels([10, 20, 50, 100]); ax.set_ylim(0, 1)
ax.set_xlabel("Sınıf başına eğitim görüntüsü"); ax.set_ylabel("Merkezlenmiş çekirdek hizalaması\n(kuantum ile RBF)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "sekil4_cka.png", dpi=200); plt.close(fig)
print(json.dumps({k: v for k, v in ozet.items() if k not in ("regresyon_temiz",)}, ensure_ascii=False, indent=1, default=str)[:4000])
