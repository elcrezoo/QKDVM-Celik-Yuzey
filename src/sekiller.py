"""Makale şekilleri: siyah-beyaz baskıya uygun, Times New Roman, başlıksız (başlık ve açıklama metindeki şekil altyazısında).

Ayırt edicilik renge değil çizgi tipi, işaretçi ve tarama desenine dayanır. Çıktı: figures/*.png (300 dpi).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).parent))
from ozellik import boz  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
R, FIG = KOK / "results", KOK / "figures"
FIG.mkdir(exist_ok=True)

# renkli akademik stil (Okabe–Ito, renk körlüğüne uygun) + gri baskı için çizgi tipi ve işaretçi yedeği
OI = {"turuncu": "#E69F00", "gok": "#56B4E9", "yesil": "#009E73", "mavi": "#0072B2", "kirmizi": "#D55E00", "pembe": "#CC79A7", "gri": "#9E9E9E"}
REF = OI["gri"]
STIL = {"dogrusal": dict(color=OI["turuncu"], ls=":", marker="D", mfc="white"),
        "polinom": dict(color=OI["yesil"], ls="-.", marker="^", mfc="white"),
        "rbf": dict(color=OI["mavi"], ls="--", marker="s", mfc=OI["mavi"]),
        "kuantum": dict(color=OI["kirmizi"], ls="-", marker="o", mfc=OI["kirmizi"])}
AD = {"kuantum": "Kuantum ZZ", "rbf": "RBF", "polinom": "Polinom", "dogrusal": "Doğrusal"}
TARAMA = {"dogrusal": (OI["turuncu"], "...."), "polinom": (OI["yesil"], "////"), "rbf": (OI["mavi"], ""), "kuantum": (OI["kirmizi"], ""),
          "tam": ("#D9D9D9", "xxxx")}
SINIF = ["Crazing", "Inclusion", "Patches", "Pitted\nsurface", "Rolled-in\nscale", "Scratches"]
SINIF_TEK = [s.replace("\n", " ") for s in SINIF]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "black", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "text.color": "black", "axes.labelcolor": "black",
    "xtick.color": "black", "ytick.color": "black", "lines.linewidth": 1.4, "lines.markersize": 5.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300, "hatch.linewidth": 0.6})
VIRGUL = FuncFormatter(lambda v, _: (f"{v:g}" if abs(v) >= 1e-9 else "0").replace(".", ","))


def bitir(fig, ad):
    for ax in fig.axes:
        if getattr(ax, "_resim", False):
            continue
        if ax.get_yscale() == "linear" and not getattr(ax, "_ykat", False):
            ax.yaxis.set_major_formatter(VIRGUL)
        if ax.get_xscale() == "linear" and not getattr(ax, "_kategorik", False):
            ax.xaxis.set_major_formatter(VIRGUL)
    fig.savefig(FIG / ad); plt.close(fig); print("yazildi", ad)


def harf(ax, h, metin):
    ax.set_title(f"({h}) {metin}", loc="left", fontsize=10)


def log_x(ax):
    ax.set_xscale("log"); ax.set_xticks([10, 20, 50, 100]); ax.set_xticklabels(["10", "20", "50", "100"]); ax.minorticks_off()


def cizgi(ax, d, x, yk, cek=("dogrusal", "polinom", "rbf", "kuantum"), xs=None, ci=True):
    for c in cek:
        g = d[d.cekirdek == c].groupby(x)[yk].agg(["mean", "std", "count"])
        if xs is not None:
            g = g.reindex(xs)
        xv = np.arange(len(g)) if xs is not None else g.index.values
        st = STIL[c]
        ax.plot(xv, g["mean"], color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"], mec=st["color"],
                label=AD[c], zorder=4 if c == "kuantum" else 3)
        if ci:
            h = 2.262 * g["std"] / np.sqrt(g["count"])
            ax.errorbar(xv, g["mean"], yerr=h, fmt="none", ecolor=st["color"], elinewidth=0.8, capsize=2.5, zorder=2)


df = pd.read_csv(KOK / "data" / "neu_tablo.csv")
s = pd.read_csv(R / "siniflandirma.csv"); s["boyut"] = s.boyut.astype(str)
r = pd.read_csv(R / "regresyon.csv"); r["boyut"] = r.boyut.astype(str)

# ---------- yöntem akışı ----------
fig, ax = plt.subplots(figsize=(7.2, 1.9)); ax.axis("off"); ax._resim = True
ax.set_xlim(0, 7.2); ax.set_ylim(0, 1.9)
kutular = ["NEU-DET\n1.799 görüntü\n6 sınıf", "Test\nbozulması\nG / B", "Öznitelik\nHOG+LBP\n334 boyut",
           "Ölçekleme\nPCA\n4 / 8 / 12", "Çekirdek\nmatrisi\nK(x, x′)", "SVM / SVR\niç CV ile\nayar",
           "Ölçüt ve\ntestler\nF1, MAE"]
w, gap = 0.92, 0.12
for i, t in enumerate(kutular):
    x = 0.04 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 0.45), w, 1.1, boxstyle="round,pad=0.01,rounding_size=0.06",
                                fc="#f2f2f2" if i == 1 else "white", ec="black", lw=0.8, ls="--" if i == 1 else "-"))
    ax.text(x + w / 2, 1.0, t, ha="center", va="center", fontsize=8, linespacing=1.25)
    if i < len(kutular) - 1:
        ax.annotate("", (x + w + gap - 0.01, 1.0), (x + w + 0.01, 1.0), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))
ax.text(3.6, 0.18, "Ölçekleme, PCA ve hiperparametreler yalnızca eğitim kümesinde öğrenilir.", ha="center", fontsize=7.6, style="italic")
bitir(fig, "s01_yontem_akisi.png")

# ---------- örnek görüntüler ve bozulmalar ----------
fig = plt.figure(figsize=(7.2, 3.0))
ornek = [df[df.y == c].iloc[3] for c in range(6)]
for i, o in enumerate(ornek):
    ax = fig.add_axes([0.005 + i * 0.1667, 0.53, 0.155, 0.37]); ax._resim = True
    ax.imshow(Image.open(KOK / o.dosya).convert("L"), cmap="gray", vmin=0, vmax=255); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(SINIF_TEK[i], fontsize=8.5)
x = np.asarray(Image.open(KOK / ornek[5].dosya).convert("L"), dtype=np.float32) / 255
kos = ["temiz", "gurultu5", "gurultu10", "gurultu20", "gurultu30", "bulanik0.5", "bulanik1", "bulanik1.5", "bulanik2"]
etk = ["Temiz", "G, σ=5", "G, σ=10", "G, σ=20", "G, σ=30", "B, σ=0,5", "B, σ=1", "B, σ=1,5", "B, σ=2"]
for i, (k, e) in enumerate(zip(kos, etk)):
    ax = fig.add_axes([0.005 + i * 0.111, 0.04, 0.103, 0.30]); ax._resim = True
    ax.imshow(boz(x, k, 7), cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(e, fontsize=7.8)
fig.text(0.005, 0.95, "(a) Hata sınıfları", fontsize=10)
fig.text(0.005, 0.41, "(b) Test koşulları (scratches örneği; G: gürültü, B: bulanıklık)", fontsize=10)
bitir(fig, "s02_ornekler_bozulmalar.png")

# ---------- öğrenme eğrisi ----------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for ax, q, h in zip(axs, ["4", "8"], "ab"):
    cizgi(ax, s[(s.boyut == q) & (s.kosul == "temiz")], "n_egitim", "f1")
    ref = s[(s.boyut == "tam") & (s.kosul == "temiz")].groupby("n_egitim").f1.mean()
    ax.plot(ref.index, ref.values, color=REF, ls="-", lw=2.2, label="RBF, tam öznitelik", zorder=1)
    log_x(ax); harf(ax, h, f"PCA, {q} boyut"); ax.set_xlabel("Sınıf başına eğitim örneği"); ax.set_ylim(0.55, 0.97)
axs[0].set_ylabel("Makro-F1")
axs[1].legend(loc="lower right")
fig.tight_layout(); bitir(fig, "s03_ogrenme_egrisi.png")

# ---------- bozulma eğrileri ----------
GUR = ["temiz", "gurultu5", "gurultu10", "gurultu20", "gurultu30"]
BUL = ["temiz", "bulanik0.5", "bulanik1", "bulanik1.5", "bulanik2"]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), sharey="row")
harfler = iter("abcd")
for i, n in enumerate([20, 100]):
    for j, (lst, bas, et, xl) in enumerate([(GUR, "Gauss gürültüsü", ["0", "5", "10", "20", "30"], "Gürültü standart sapması σ (0–255 ölçeği)"),
                                            (BUL, "Gauss bulanıklığı", ["0", "0,5", "1", "1,5", "2"], "Bulanıklık standart sapması σ (piksel)")]):
        ax = axs[i, j]; ax._kategorik = True
        cizgi(ax, s[(s.boyut == "8") & (s.n_egitim == n) & s.kosul.isin(lst)], "kosul", "f1", xs=lst)
        ref = s[(s.boyut == "tam") & (s.n_egitim == n)].groupby("kosul").f1.mean().reindex(lst)
        ax.plot(range(5), ref.values, color=REF, lw=2.2, label="RBF, tam öznitelik", zorder=1)
        ax.set_xticks(range(5)); ax.set_xticklabels(et); harf(ax, next(harfler), f"{bas}, n = {n}"); ax.set_xlabel(xl)
    axs[i, 0].set_ylabel("Makro-F1")
axs[0, 1].legend(loc="upper right")
fig.tight_layout(); bitir(fig, "s04_bozulma_egrileri.png")

# ---------- göreli düşüş ısı haritası ----------
p0 = s[s.kosul == "temiz"].set_index(["tekrar", "n_egitim", "boyut", "cekirdek"]).f1
s["dusus"] = 100 * (1 - s.f1 / s.set_index(["tekrar", "n_egitim", "boyut", "cekirdek"]).index.map(p0).values)
H = s[(s.boyut == "8") & (s.n_egitim == 100) & (s.kosul != "temiz")].groupby(["cekirdek", "kosul"]).dusus.mean().unstack()
H = H.reindex(index=["dogrusal", "polinom", "rbf", "kuantum"], columns=GUR[1:] + BUL[1:])
fig, ax = plt.subplots(figsize=(7.2, 2.2)); ax.grid(False); ax._resim = True
im = ax.imshow(H.values, cmap="Reds", vmin=0, vmax=90, aspect="auto")
for (a, b), val in np.ndenumerate(H.values):
    ax.text(b, a, f"{val:.0f}", ha="center", va="center", fontsize=8.5, color="white" if val > 52 else "black")
ax.set_yticks(range(4)); ax.set_yticklabels([AD[c] for c in H.index])
ax.set_xticks(range(8)); ax.set_xticklabels(["G, σ=5", "G, σ=10", "G, σ=20", "G, σ=30", "B, σ=0,5", "B, σ=1", "B, σ=1,5", "B, σ=2"])
for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Göreli düşüş (%)"); cb.outline.set_linewidth(0.5)
cb.ax._resim = True
bitir(fig, "s05_dusus_isi_haritasi.png")

# ---------- eşleştirilmiş fark ormanı ----------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
for ax, q, h in zip(axs, ["4", "8"], "ab"):
    for c, kay in [("dogrusal", -0.2), ("polinom", 0), ("rbf", 0.2)]:
        sat = []
        for n in [10, 20, 50, 100]:
            w = s[(s.boyut == q) & (s.n_egitim == n) & (s.kosul == "temiz")].pivot(index="tekrar", columns="cekirdek", values="f1")
            dd = w.kuantum - w[c]; sat.append((dd.mean(), 2.262 * dd.std() / np.sqrt(len(dd))))
        m, hh = np.array(sat).T; st = STIL[c]
        ax.errorbar(m, np.arange(4) + kay, xerr=hh, fmt=st["marker"], color=st["color"], mfc=st["mfc"], mec=st["color"],
                    capsize=2.5, elinewidth=0.9, label=f"Kuantum − {AD[c]}")
    ax.axvline(0, color="black", lw=0.8); ax.set_yticks(range(4)); ax.set_yticklabels(["10", "20", "50", "100"])
    harf(ax, h, f"PCA, {q} boyut"); ax.set_xlabel("Makro-F1 farkı"); ax.grid(axis="y", visible=False); ax._ykat = True
axs[0].set_ylabel("Sınıf başına eğitim örneği")
fig.tight_layout(); fig.legend(*axs[1].get_legend_handles_labels(), ncols=3, loc="lower center", bbox_to_anchor=(0.5, -0.07))
bitir(fig, "s06_fark_ormani.png")

# ---------- regresyon ----------
rr = r.groupby(["tekrar", "n_egitim", "boyut", "cekirdek", "kosul"])[["mae", "mae_taban", "spearman"]].mean().reset_index()
rr["iyilesme"] = 100 * (1 - rr.mae / rr.mae_taban)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax = axs[0]; cizgi(ax, rr[(rr.boyut == "8") & (rr.kosul == "temiz")], "n_egitim", "iyilesme")
ref = rr[(rr.boyut == "tam") & (rr.kosul == "temiz")].groupby("n_egitim").iyilesme.mean()
ax.plot(ref.index, ref.values, color=REF, lw=2.2, label="RBF, tam öznitelik", zorder=1)
ax.axhline(0, color="black", lw=0.8); log_x(ax); ax.set_xlabel("Sınıf başına eğitim örneği"); ax.set_ylabel("MAE iyileşmesi (%)")
harf(ax, "a", "Sınıf ortalamasına göre iyileşme"); ax.legend(loc="upper left", fontsize=7.5)
ax = axs[1]; ax._kategorik = True
rs = r[(r.kosul == "temiz") & (r.n_egitim == 100) & (r.boyut == "8")].groupby(["sinif", "cekirdek"]).spearman.mean().unstack()
for k, c in enumerate(["dogrusal", "polinom", "rbf", "kuantum"]):
    fc, ht = TARAMA[c]
    ax.bar(np.arange(6) + (k - 1.5) * 0.2, rs[c], width=0.19, color=fc, hatch=ht, edgecolor="black", lw=0.5, label=AD[c])
ax.set_xticks(range(6)); ax.set_xticklabels(SINIF, fontsize=7.5); ax.set_ylabel("Spearman ρ"); ax.set_ylim(0, 0.8)
harf(ax, "b", "Sınıf bazında sıralama uyumu (n = 100)"); ax.grid(axis="x", visible=False); ax.legend(ncols=2, loc="upper right", fontsize=7.5)
fig.tight_layout(); bitir(fig, "s07_regresyon.png")

# ---------- CKA, bant genişliği, süre ----------
q = s[(s.cekirdek == "kuantum") & (s.kosul == "temiz")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
ax = axs[0]
for qq, ls, mk, mf, rk in [("4", "--", "s", "white", OI["gok"]), ("8", "-", "o", OI["kirmizi"], OI["kirmizi"])]:
    g = q[q.boyut == qq].groupby("n_egitim").cka_rbf.agg(["mean", "std"])
    ax.errorbar(g.index, g["mean"], g["std"], color=rk, ls=ls, marker=mk, mfc=mf, capsize=2.5, elinewidth=0.8, label=f"{qq} kubit")
log_x(ax); ax.set_ylim(0, 1); ax.set_xlabel("Sınıf başına örnek"); ax.set_ylabel("CKA"); harf(ax, "a", "Çekirdek hizalaması"); ax.legend(loc="lower right")
ax = axs[1]; ax._kategorik = True
bws = sorted(q.bw.dropna().unique()); bwd = q.groupby(["boyut", "bw"]).size().unstack(0).reindex(bws).fillna(0)
for k, (qq, fc, ht) in enumerate([("4", OI["gok"], "////"), ("8", OI["kirmizi"], "")]):
    ax.bar(np.arange(len(bws)) + (k - 0.5) * 0.38, bwd[qq], width=0.36, color=fc, hatch=ht, edgecolor="black", lw=0.5, label=f"{qq} kubit")
ax.set_xticks(range(len(bws))); ax.set_xticklabels([f"{b:g}".replace(".", ",") for b in bws], fontsize=7.5, rotation=30)
ax.set_xlabel("Seçilen b"); ax.set_ylabel("Seçilme sayısı"); harf(ax, "b", "Bant genişliği"); ax.legend(); ax.grid(axis="x", visible=False)
ax = axs[2]
sr = s[(s.kosul == "temiz") & (s.boyut == "8")].groupby(["n_egitim", "cekirdek"]).sure_s.mean().unstack()
for c in ["dogrusal", "polinom", "rbf", "kuantum"]:
    st = STIL[c]; ax.plot(sr.index, sr[c], color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"], mec=st["color"], label=AD[c])
ax.set_yscale("log"); log_x(ax); ax.set_xlabel("Sınıf başına örnek"); ax.set_ylabel("Süre (s)"); harf(ax, "c", "Eğitim ve ayar süresi")
ax.legend(fontsize=7)
fig.tight_layout(); bitir(fig, "s08_cka_bw_sure.png")

# ---------- tam veri ve iyileştirme ----------
v = pd.read_csv(R / "iyilestirme.csv"); t = pd.read_csv(R / "tahminler.csv")
MOD = [("RBF-tam", "RBF, tam öznitelik (334)", "s", REF), ("RBF-12", "RBF, 12 boyut", "s", OI["mavi"]),
       ("ZZ-r2-12q", "Kuantum ZZ, 12 kubit", "o", OI["kirmizi"]), ("RBF-8", "RBF, 8 boyut", "s", OI["mavi"]),
       ("Z-8q", "Kuantum Z (dolanıksız), 8 kubit", "o", OI["kirmizi"]), ("PQK-8q", "Kuantum PQK, 8 kubit", "o", OI["kirmizi"]),
       ("ZZ-r2-8q", "Kuantum ZZ (2 katman), 8 kubit", "o", OI["kirmizi"]), ("ZZ-r1-8q", "Kuantum ZZ (1 katman), 8 kubit", "o", OI["kirmizi"]),
       ("Polinom-8", "Polinom, 8 boyut", "^", OI["yesil"]), ("Dogrusal-8", "Doğrusal, 8 boyut", "D", OI["turuncu"])]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
for ax, k, h, bas in [(axs[0], "temiz", "a", "Temiz test"), (axs[1], "gurultu5", "b", "Gürültülü test (σ = 5)")]:
    g = v[v.kosul == k].groupby("model").f1.agg(["mean", "std", "count"])
    for i, (m, ad, mk, mf) in enumerate(MOD[::-1]):
        hh = 2.262 * g.loc[m, "std"] / np.sqrt(g.loc[m, "count"])
        ax.errorbar(g.loc[m, "mean"], i, xerr=hh, fmt=mk, color=mf, mfc=mf, mec="black", mew=0.5, ms=6, capsize=2.5, elinewidth=0.9)
    ax.set_yticks(range(len(MOD))); ax.set_yticklabels([a for _, a, _, _ in MOD[::-1]], fontsize=8)
    harf(ax, h, bas); ax.set_xlabel("Makro-F1"); ax.grid(axis="y", visible=False); ax._ykat = True
fig.tight_layout(); bitir(fig, "s09_tam_veri_modeller.png")

sec = [("RBF-tam", "RBF, tam öznitelik"), ("RBF-8", "RBF, 8 boyut"), ("ZZ-r2-8q", "Kuantum ZZ, 8 kubit")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
for ax, (m, ad), h in zip(axs, sec, "abc"):
    ax._resim = True
    tt = t[t.model == m]; C = confusion_matrix(tt.gercek, tt.tahmin, normalize="true") * 100
    ax.grid(False); ax.imshow(C, cmap="Blues", vmin=0, vmax=100)
    for (a, b), val in np.ndenumerate(C):
        if round(val) >= 1:
            ax.text(b, a, f"{val:.0f}", ha="center", va="center", fontsize=7, color="white" if val > 50 else "black")
    ab = ["Cr", "In", "Pa", "PS", "RS", "Sc"]
    ax.set_xticks(range(6)); ax.set_xticklabels(ab, fontsize=8); ax.set_yticks(range(6)); ax.set_yticklabels(ab, fontsize=8)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5)
    harf(ax, h, ad); ax.set_xlabel("Tahmin edilen sınıf")
axs[0].set_ylabel("Gerçek sınıf")
fig.tight_layout(); bitir(fig, "s10_karisiklik.png")

fig, ax = plt.subplots(figsize=(7.2, 2.7)); ax._kategorik = True
mods = [("Dogrusal-8", "Doğrusal, 8 boyut", "dogrusal"), ("RBF-8", "RBF, 8 boyut", "rbf"), ("ZZ-r2-8q", "Kuantum ZZ, 8 kubit", "kuantum"),
        ("RBF-tam", "RBF, tam öznitelik", "tam")]
for k, (m, ad, key) in enumerate(mods):
    tt = t[t.model == m]; f = f1_score(tt.gercek, tt.tahmin, average=None); fc, ht = TARAMA[key]
    ax.bar(np.arange(6) + (k - 1.5) * 0.2, f, width=0.19, color=fc, hatch=ht, edgecolor="black", lw=0.5, label=ad)
ax.set_xticks(range(6)); ax.set_xticklabels(SINIF_TEK); ax.set_ylim(0.6, 1.0); ax.set_ylabel("F1")
ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0)); ax.grid(axis="x", visible=False)
bitir(fig, "s11_sinif_f1.png")

# ---------- kubit taraması (D4) ----------
kt = pd.read_csv(R / "kubit_taramasi.csv"); kl = pd.read_csv(R / "kubit_taramasi_zz2lin.csv"); iyr = pd.read_csv(R / "iyilestirme.csv")
ref_tam = iyr[(iyr.model == "RBF-tam") & (iyr.kosul == "temiz")].f1.mean()
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
for m, c in [("RBF", "rbf"), ("ZZ", "kuantum")]:
    g = kt[(kt.model == m) & (kt.kosul == "temiz")].groupby("kubit").f1.agg(["mean", "std", "count"])
    st = STIL[c]; h = 2.262 * g["std"] / np.sqrt(g["count"])
    ax.errorbar(g.index, g["mean"], h, color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"], mec=st["color"], capsize=2.5, elinewidth=0.8, label=AD[c])
g = kl[(kl.model == "ZZ") & (kl.kosul == "temiz")].groupby("kubit").f1.agg(["mean", "std", "count"]); h = 2.262 * g["std"] / np.sqrt(g["count"])
ax.errorbar(g.index, g["mean"], h, color=OI["pembe"], ls=":", marker="^", mfc="white", mec=OI["pembe"], capsize=2.5, elinewidth=0.8, label="Donanıma uygun ZZ")
ax.axhline(ref_tam, color=REF, lw=2.2, label="RBF, tam öznitelik", zorder=1)
ax.set_xticks([4, 6, 8, 10, 12, 14, 16]); ax.set_xlabel("Kubit sayısı (PCA boyutu)"); ax.set_ylabel("Makro-F1"); harf(ax, "a", "Temiz test")
ax.legend(loc="lower right")
ax = axs[1]
for m, c in [("RBF", "rbf"), ("ZZ", "kuantum")]:
    g = kt[(kt.model == m) & (kt.kosul == "temiz")].groupby("kubit").sure_s.mean(); st = STIL[c]
    ax.plot(g.index, g.values, color=st["color"], ls=st["ls"], marker=st["marker"], mfc=st["mfc"], mec=st["color"], label=AD[c])
g = kl[(kl.model == "ZZ") & (kl.kosul == "temiz")].groupby("kubit").sure_s.mean()
ax.plot(g.index, g.values, color=OI["pembe"], ls=":", marker="^", mfc="white", mec=OI["pembe"], label="Donanıma uygun ZZ")
ax.set_yscale("log"); ax.set_xticks([4, 6, 8, 10, 12, 14, 16]); ax.set_xlabel("Kubit sayısı (PCA boyutu)"); ax.set_ylabel("Kat başına süre (s)")
harf(ax, "b", "Eğitim ve ayar süresi"); ax.legend(loc="upper left")
fig.tight_layout(); bitir(fig, "s12_kubit_taramasi.png")
print("bitti")
