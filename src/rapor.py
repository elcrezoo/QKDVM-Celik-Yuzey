"""Proje raporunu makale biçiminde (Word) sonuç dosyalarından üretir: rapor/On_Degerlendirme_Raporu.docx

Biçim: Times New Roman, siyah-beyaz, IEEE atıf düzeni (her kaynak ayrı köşeli parantezde, ilk atıf sırasına göre numaralı),
tablo başlığı tablonun üstünde, şekil başlığı şeklin altında, ikisi de ortalı. Tüm sayılar results/ altındaki CSV dosyalarından okunur.
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from scipy.stats import binomtest, wilcoxon

KOK = Path(__file__).resolve().parents[1]
R, FIG, TAB = KOK / "results", KOK / "figures", KOK / "results" / "tablolar"

# ---------------- veri ----------------
veri = pd.read_csv(KOK / "data" / "neu_tablo.csv")
s = pd.read_csv(R / "siniflandirma.csv"); s["boyut"] = s.boyut.astype(str)
r = pd.read_csv(R / "regresyon.csv"); r["boyut"] = r.boyut.astype(str)
ts = pd.read_csv(R / "tam_siniflandirma.csv"); ts["boyut"] = ts.boyut.astype(str)
trg = pd.read_csv(R / "tam_regresyon.csv"); trg["boyut"] = trg.boyut.astype(str)
iy = pd.read_csv(R / "iyilestirme.csv")
oz = json.load(open(R / "ozet.json", encoding="utf8"))
wt = pd.read_csv(TAB / "wilcoxon_siniflandirma.csv"); wt["boyut"] = wt.boyut.astype(str)
mc = pd.read_csv(TAB / "mcnemar_kuantum_rbf.csv"); mc["boyut"] = mc.boyut.astype(str)
dw = pd.read_csv(TAB / "wilcoxon_dusus_kuantum_rbf.csv")


def tr(x, n=3):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def pt(p):
    return "< 0,001" if p < 0.001 else "= " + tr(p, 3)


f1 = s.groupby(["boyut", "n_egitim", "kosul", "cekirdek"]).f1.agg(["mean", "std"])
F = lambda q, n, c, k="temiz": f1.loc[(q, n, k, c), "mean"]
SD = lambda q, n, c, k="temiz": f1.loc[(q, n, k, c), "std"]
rr = r.groupby(["tekrar", "n_egitim", "boyut", "cekirdek", "kosul"])[["mae", "mae_taban", "spearman"]].mean().reset_index()
rm = rr.groupby(["boyut", "n_egitim", "kosul", "cekirdek"])[["mae", "mae_taban", "spearman"]].mean()
tf = ts.groupby(["boyut", "cekirdek", "kosul"]).f1.agg(["mean", "std"])
trr = trg.groupby(["kat", "boyut", "cekirdek"])[["mae", "mae_taban", "spearman"]].mean().reset_index()
tm = trr.groupby(["boyut", "cekirdek"])[["mae", "mae_taban", "spearman"]].mean()
vf = iy.groupby(["model", "kosul"]).f1.agg(["mean", "std"])
V = lambda m, k="temiz": vf.loc[(m, k), "mean"]
mc_t = mc[mc.kosul == "temiz"].set_index(["boyut", "n_egitim"])
cka = pd.DataFrame(oz["cka"]); cka["boyut"] = cka.boyut.astype(str); cka = cka.set_index(["boyut", "n_egitim"])["mean"]
sure = oz["egitim_suresi_s"]
n_rbf_iyi = int(((mc.p_holm < .05) & (mc.c > mc.b)).sum()); n_q_iyi = int(((mc.p_holm < .05) & (mc.b > mc.c)).sum())
isure = iy[iy.kosul == "temiz"].groupby("model").sure_s.mean()


def wpair(a, b, kos="temiz"):
    w = iy[iy.kosul == kos].pivot(index="kat", columns="model", values="f1")
    return (w[a] - w[b]).mean(), wilcoxon(w[a], w[b], zero_method="zsplit").pvalue, int((w[a] > w[b]).sum())


w8 = ts[(ts.boyut == "8") & (ts.kosul == "temiz")].pivot(index="kat", columns="cekirdek", values="f1")
q8 = ts[(ts.boyut == "8") & (ts.kosul == "temiz") & (ts.cekirdek == "kuantum")]; b8, c8 = int(q8.b.sum()), int(q8.c.sum())
w_tq = trr[trr.boyut == "8"].pivot(index="kat", columns="cekirdek", values="mae"); tb_t = trr[trr.boyut == "8"].groupby("kat").mae_taban.first()
d12, p12, _ = wpair("ZZ-r2-12q", "RBF-12"); d8, p8, _ = wpair("ZZ-r2-8q", "RBF-8"); dpqk, ppqk, _ = wpair("PQK-8q", "RBF-8")
dqq, pqq, _ = wpair("ZZ-r2-12q", "ZZ-r2-8q"); dz, pz, _ = wpair("Z-8q", "ZZ-r2-8q")
# D4 kubit taraması ve D5 donanım gürültüsü
kt = pd.read_csv(R / "kubit_taramasi.csv"); kl = pd.read_csv(R / "kubit_taramasi_zz2lin.csv"); dn = pd.read_csv(R / "donanim_gurultusu.csv")
KQ = sorted(kt.kubit.unique())
def kts(q, m, k="temiz"):
    return kt[(kt.kubit == q) & (kt.model == m) & (kt.kosul == k)].sort_values("kat").f1.values
def kls(q, m="ZZ", k="temiz"):
    return kl[(kl.kubit == q) & (kl.model == m) & (kl.kosul == k)].sort_values("kat").f1.values
def klw(q, ref="RBF", k="temiz"):
    a = kls(q, "ZZ", k); b = kls(q, "RBF", k) if ref == "RBF" else kts(q, "ZZ", k)
    return (a - b).mean(), wilcoxon(a, b, zero_method="zsplit").pvalue
def ktw(q, k="temiz"):
    a, b = kts(q, "ZZ", k), kts(q, "RBF", k); return (a - b).mean(), wilcoxon(a, b, zero_method="zsplit").pvalue
ksure = kt[kt.kosul == "temiz"].groupby(["model", "kubit"]).sure_s.mean()
ktop = kt[(kt.kosul == "temiz") & (kt.model == "ZZ")].groupby("kubit").sure_s.sum() / 60
lsure = kl[(kl.kosul == "temiz") & (kl.model == "ZZ")].groupby("kubit").sure_s.mean()
DN = dn.groupby("harita")[["f1_ideal", "f1_shots", "f1_gurultu", "f1_rbf", "K_ideal_ort", "K_gurultu_ort", "K_mae", "K_kor", "cz"]].agg(["mean", "std"])
M = lambda h, c: DN.loc[h, (c, "mean")]; S = lambda h, c: DN.loc[h, (c, "std")]
def dnp(h, a, b):
    g = dn[dn.harita == h]; return wilcoxon(g[a], g[b], zero_method="zsplit").pvalue
p_qd = wilcoxon(w8.kuantum, w8.dogrusal).pvalue; p_qr = wilcoxon(w8.kuantum, w8.rbf, zero_method="zsplit").pvalue
p_mc8 = binomtest(b8, b8 + c8).pvalue
p_reg_taban = wilcoxon(w_tq.kuantum, tb_t, alternative="less").pvalue; p_reg_qr = wilcoxon(w_tq.kuantum, w_tq.rbf).pvalue
iyilesme_q = 100 * (1 - tm.loc[("8", "kuantum"), "mae"] / tm.loc[("8", "kuantum"), "mae_taban"])
iyilesme_r = 100 * (1 - tm.loc[("8", "rbf"), "mae"] / tm.loc[("8", "rbf"), "mae_taban"])

# ---------------- kaynakça (IEEE, ilk atıf sırası) ----------------
KAYNAK = {
    "tang": "B. Tang, L. Chen, W. Sun, and Z.-K. Lin, “Review of surface defect detection of steel products based on machine vision,” "
            "IET Image Processing, vol. 17, no. 2, pp. 303–322, 2023, doi: 10.1049/ipr2.12647.",
    "song": "K. Song and Y. Yan, “A noise robust method based on completed local binary patterns for hot-rolled steel strip surface "
            "defects,” Applied Surface Science, vol. 285, pp. 858–864, 2013, doi: 10.1016/j.apsusc.2013.09.002.",
    "he": "Y. He, K. Song, Q. Meng, and Y. Yan, “An end-to-end steel surface defect detection approach via fusing multiple hierarchical "
          "features,” IEEE Transactions on Instrumentation and Measurement, vol. 69, no. 4, pp. 1493–1504, 2020, doi: 10.1109/TIM.2019.2915404.",
    "cortes": "C. Cortes and V. Vapnik, “Support-vector networks,” Machine Learning, vol. 20, no. 3, pp. 273–297, 1995, doi: 10.1007/BF00994018.",
    "drucker": "H. Drucker, C. J. C. Burges, L. Kaufman, A. Smola, and V. Vapnik, “Support vector regression machines,” in Advances in "
               "Neural Information Processing Systems 9, 1997, pp. 155–161.",
    "havlicek": "V. Havlíček, A. D. Córcoles, K. Temme, A. W. Harrow, A. Kandala, J. M. Chow, and J. M. Gambetta, “Supervised learning with "
                "quantum-enhanced feature spaces,” Nature, vol. 567, pp. 209–212, 2019, doi: 10.1038/s41586-019-0980-2.",
    "schuld": "M. Schuld and N. Killoran, “Quantum machine learning in feature Hilbert spaces,” Physical Review Letters, vol. 122, "
              "Art. no. 040504, 2019, doi: 10.1103/PhysRevLett.122.040504.",
    "huang": "H.-Y. Huang, M. Broughton, M. Mohseni, R. Babbush, S. Boixo, H. Neven, and J. R. McClean, “Power of data in quantum machine "
             "learning,” Nature Communications, vol. 12, Art. no. 2631, 2021, doi: 10.1038/s41467-021-22539-9.",
    "shaydulin": "R. Shaydulin and S. M. Wild, “Importance of kernel bandwidth in quantum machine learning,” Physical Review A, vol. 106, "
                 "Art. no. 042407, 2022, doi: 10.1103/PhysRevA.106.042407.",
    "thanasilp": "S. Thanasilp, S. Wang, M. Cerezo, and Z. Holmes, “Exponential concentration in quantum kernel methods,” Nature "
                 "Communications, vol. 15, Art. no. 5200, 2024, doi: 10.1038/s41467-024-49287-w.",
    "schnabel": "J. Schnabel and M. Roth, “Quantum kernel methods under scrutiny: A benchmarking study,” Quantum Machine Intelligence, "
                "vol. 7, no. 1, Art. no. 58, 2025, doi: 10.1007/s42484-025-00273-5.",
    "florez": "R. Flórez-Ablan, M. Roth, and J. Schnabel, “On the similarity of bandwidth-tuned quantum kernels and classical kernels,” "
              "Quantum Science and Technology, vol. 10, no. 3, Art. no. 035051, 2025, doi: 10.1088/2058-9565/ade7ad.",
    "bowles": "J. Bowles, S. Ahmed, and M. Schuld, “Better than classical? The subtle art of benchmarking quantum machine learning "
              "models,” arXiv preprint arXiv:2403.07059, 2024.",
    "beaulieu": "D. Beaulieu, D. Miracle, A. Pham, and W. Scherr, “Quantum kernel for image classification of real world manufacturing "
                "defects,” arXiv preprint arXiv:2212.08693, 2022.",
    "herrero": "P. Herrero Gómez, A. Jimeno Morenilla, D. Muñoz-Hernández, and H. Mora Mora, “Spectral phase encoding for quantum kernel "
               "methods,” arXiv preprint arXiv:2602.19644, 2026.",
    "hendrycks": "D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and perturbations,” in "
                 "Proc. International Conference on Learning Representations (ICLR), 2019.",
    "dalal": "N. Dalal and B. Triggs, “Histograms of oriented gradients for human detection,” in Proc. IEEE Conference on Computer Vision "
             "and Pattern Recognition (CVPR), vol. 1, 2005, pp. 886–893, doi: 10.1109/CVPR.2005.177.",
    "ojala": "T. Ojala, M. Pietikäinen, and T. Mäenpää, “Multiresolution gray-scale and rotation invariant texture classification with "
             "local binary patterns,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 24, no. 7, pp. 971–987, 2002, "
             "doi: 10.1109/TPAMI.2002.1017623.",
    "pedregosa": "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” Journal of Machine Learning Research, vol. 12, "
                 "pp. 2825–2830, 2011.",
    "qiskit": "A. Javadi-Abhari et al., “Quantum computing with Qiskit,” arXiv preprint arXiv:2405.08810, 2024.",
    "wilcoxon": "F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bulletin, vol. 1, no. 6, pp. 80–83, 1945, doi: 10.2307/3001968.",
    "dietterich": "T. G. Dietterich, “Approximate statistical tests for comparing supervised classification learning algorithms,” "
                  "Neural Computation, vol. 10, no. 7, pp. 1895–1923, 1998, doi: 10.1162/089976698300017197.",
    "holm": "S. Holm, “A simple sequentially rejective multiple test procedure,” Scandinavian Journal of Statistics, vol. 6, no. 2, "
            "pp. 65–70, 1979.",
    "demsar": "J. Demšar, “Statistical comparisons of classifiers over multiple data sets,” Journal of Machine Learning Research, "
              "vol. 7, pp. 1–30, 2006.",
    "kornblith": "S. Kornblith, M. Norouzi, H. Lee, and G. Hinton, “Similarity of neural network representations revisited,” in Proc. "
                 "36th International Conference on Machine Learning (ICML), PMLR, vol. 97, 2019, pp. 3519–3529.",
    "hubregtsen": "T. Hubregtsen, D. Wierichs, E. Gil-Fuster, P.-J. H. S. Derks, P. K. Faehrmann, and J. J. Meyer, “Training quantum "
                  "embedding kernels on near-term quantum computers,” Physical Review A, vol. 106, Art. no. 042431, 2022, "
                  "doi: 10.1103/PhysRevA.106.042431.",
    "glick": "J. R. Glick, T. P. Gujarati, A. D. Córcoles, Y. Kim, A. Kandala, J. M. Gambetta, and K. Temme, “Covariant quantum kernels "
             "for data with group structure,” Nature Physics, vol. 20, pp. 479–483, 2024, doi: 10.1038/s41567-023-02340-9.",
}
SIRA = []


def a(*anahtar):
    """Atıf: her kaynak ayrı köşeli parantezde, numara ilk atıf sırasına göre."""
    out = []
    for k in anahtar:
        if k not in SIRA:
            SIRA.append(k)
        out.append(f"[{SIRA.index(k) + 1}]")
    return ", ".join(out)


# ---------------- belge biçimi ----------------
YAZI = "Times New Roman"
d = Document()


def font_ayarla(stil, boyut, kalin=None, italik=None):
    stil.font.name = YAZI; stil.font.size = Pt(boyut); stil.font.color.rgb = RGBColor(0, 0, 0)
    rpr = stil.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for k in ["w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"]:
        rf.set(qn(k), YAZI)
    for k in ["w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"]:
        if rf.get(qn(k)) is not None:
            del rf.attrib[qn(k)]
    if kalin is not None: stil.font.bold = kalin
    if italik is not None: stil.font.italic = italik


st = d.styles["Normal"]; font_ayarla(st, 12)
st.paragraph_format.space_after = Pt(6); st.paragraph_format.space_before = Pt(0); st.paragraph_format.line_spacing = 1.5
for h, boyut, it in [("Heading 1", 12, False), ("Heading 2", 12, False), ("Heading 3", 12, True)]:
    font_ayarla(d.styles[h], boyut, kalin=True, italik=it)
    pf = d.styles[h].paragraph_format; pf.space_before = Pt(12); pf.space_after = Pt(6); pf.line_spacing = 1.5; pf.keep_with_next = True
for ad_ in ["List Bullet", "Title"]:
    font_ayarla(d.styles[ad_], 12)
from docx.enum.style import WD_STYLE_TYPE
for ad_ in ["TOC 1", "TOC 2"]:
    try:
        stl = d.styles[ad_]
    except KeyError:
        stl = d.styles.add_style(ad_, WD_STYLE_TYPE.PARAGRAPH); stl.base_style = d.styles["Normal"]
    font_ayarla(stl, 11); stl.paragraph_format.space_after = Pt(0); stl.paragraph_format.line_spacing = 1.15
for sec in d.sections:
    sec.left_margin = sec.right_margin = Cm(2.5); sec.top_margin = sec.bottom_margin = Cm(2.5)
sayac = {"sekil": 0, "tablo": 0}


def p(metin, kalin=False, italik=False, hiza=None, boyut=None, aralik=None, sonra=None, girinti=True):
    par = d.add_paragraph()
    for i, parca in enumerate(metin.split("**")):
        for j, alt in enumerate(parca.split("__")):
            run = par.add_run(alt); run.bold = kalin or (i % 2 == 1); run.italic = italik or (j % 2 == 1)
            if boyut: run.font.size = Pt(boyut)
    par.alignment = hiza if hiza is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
    if hiza is None and girinti: par.paragraph_format.first_line_indent = Cm(1.0)
    if aralik: par.paragraph_format.line_spacing = aralik
    if sonra is not None: par.paragraph_format.space_after = Pt(sonra)
    return par


def baslik(metin, seviye):
    return d.add_heading(metin, seviye)


def sekil(dosya, yazi, gen=16.0):
    sayac["sekil"] += 1
    d.add_picture(str(FIG / dosya), width=Cm(gen))
    pr = d.paragraphs[-1]; pr.alignment = WD_ALIGN_PARAGRAPH.CENTER; pr.paragraph_format.keep_with_next = True
    pr.paragraph_format.space_before = Pt(6); pr.paragraph_format.line_spacing = 1.0
    p(f"**Şekil {sayac['sekil']}.** {yazi}", hiza=WD_ALIGN_PARAGRAPH.CENTER, boyut=10, aralik=1.15, sonra=12)


def kenar(hucre, **taraflar):
    tcPr = hucre._tc.get_or_add_tcPr(); b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for taraf, kal in taraflar.items():
        e = OxmlElement(f"w:{taraf}"); e.set(qn("w:val"), "single" if kal else "nil")
        if kal: e.set(qn("w:sz"), str(kal)); e.set(qn("w:color"), "000000"); e.set(qn("w:space"), "0")
        b.append(e)


def tablo(baslik_, satirlar, sutunlar, vurgu=None, genislik=None, not_=None, sola=(0,)):
    """Üç çizgili akademik tablo; başlık üstte ve ortalı."""
    sayac["tablo"] += 1
    cap = p(f"**Tablo {sayac['tablo']}.** {baslik_}", hiza=WD_ALIGN_PARAGRAPH.CENTER, boyut=10, aralik=1.15, sonra=4)
    cap.paragraph_format.keep_with_next = True; cap.paragraph_format.space_before = Pt(6)
    t = d.add_table(rows=1, cols=len(sutunlar)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, c in enumerate(sutunlar):
        t.rows[0].cells[i].text = c
    for si, s_ in enumerate(satirlar):
        cells = t.add_row().cells
        for i, v in enumerate(s_):
            cells[i].text = str(v)
    son = len(t.rows) - 1
    for ri, row in enumerate(t.rows):
        for ci, c in enumerate(row.cells):
            kenar(c, top=12 if ri == 0 else None, bottom=8 if ri == 0 else (12 if ri == son else None), left=None, right=None)
            for pp in c.paragraphs:
                pp.paragraph_format.space_after = Pt(1); pp.paragraph_format.space_before = Pt(1)
                pp.paragraph_format.line_spacing = 1.0; pp.paragraph_format.first_line_indent = Cm(0)
                pp.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci in sola else WD_ALIGN_PARAGRAPH.CENTER
                pp.paragraph_format.keep_with_next = ri < son
                for rn in pp.runs:
                    rn.font.size = Pt(10); rn.font.name = YAZI
                    rn.bold = ri == 0 or bool(vurgu and (ri - 1) in vurgu)
    if genislik:
        for row in t.rows:
            for c, w in zip(row.cells, genislik): c.width = Cm(w)
    if not_:
        p(not_, hiza=WD_ALIGN_PARAGRAPH.LEFT, boyut=9, aralik=1.0, sonra=10).paragraph_format.space_before = Pt(3)
    else:
        d.add_paragraph().paragraph_format.space_after = Pt(4)


def madde(metin):
    par = d.add_paragraph(style="List Bullet")
    for i, parca in enumerate(metin.split("**")):
        par.add_run(parca).bold = i % 2 == 1
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return par


def icindekiler():
    run = d.add_paragraph().add_run()
    for tag, txt in [("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None), (None, ""), ("end", None)]:
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); run._r.append(e)
        elif txt:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; run._r.append(e)
        else:
            t_ = OxmlElement("w:t"); t_.text = "İçindekiler tablosunu güncellemek için bu alana sağ tıklayıp \"Alanı Güncelleştir\" seçin."; run._r.append(t_)


def sayfa_no(bolum):
    par = bolum.footer.paragraphs[0]; par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run(); run.font.name = YAZI; run.font.size = Pt(10)
    for tag, txt in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); run._r.append(e)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; run._r.append(e)


def bos(n=1, boyut=12):
    for _ in range(n):
        pr = d.add_paragraph(); pr.paragraph_format.space_after = Pt(0)
        pr.add_run("").font.size = Pt(boyut)


def ortala(metin, boyut=12, kalin=False, sonra=0, italik=False):
    return p(metin, kalin=kalin, italik=italik, hiza=WD_ALIGN_PARAGRAPH.CENTER, boyut=boyut, aralik=1.15, sonra=sonra)


BASLIK_TR = ("Kuantum ve Klasik Çekirdekli Destek Vektör Makineleri ile Çelik Yüzey Hatası Sınıflandırması ve Regresyonu: "
             "Kısıtlı Veri ve Görüntü Bozulması Altında Deneysel Bir Değerlendirme")
BASLIK_EN = ("Quantum and Classical Kernel Support Vector Machines for Steel Surface Defect Classification and Regression: "
             "An Empirical Evaluation under Limited Data and Image Degradation")

# ================= KAPAK =================
ortala("T.C.", 12, True); ortala("KARABÜK ÜNİVERSİTESİ", 12, True); ortala("LİSANSÜSTÜ EĞİTİM ENSTİTÜSÜ", 12, True)
ortala("MEKATRONİK MÜHENDİSLİĞİ ANABİLİM DALI", 12, True)
bos(4)
ortala(BASLIK_TR.upper(), 14, True, sonra=18)
bos(1)
ortala("MAKİNE ÖĞRENMESİ DERSİ", 12, True); ortala("DÖNEM PROJESİ ÖN DEĞERLENDİRME RAPORU", 12, True)
bos(4)
ortala("Hazırlayan", 12, True); ortala("Enes BOZKURT", 12); ortala("Öğrenci No: 2628133005", 12, sonra=12)
ortala("Ders Sorumlusu", 12, True); ortala("Doç. Dr. Yasin ORTAKCI", 12)
bos(3)
ortala("KARABÜK", 12, True); ortala("Aralık 2026", 12, True)

# ================= İÇİNDEKİLER =================
ic = d.add_section(WD_SECTION.NEW_PAGE)
ortala("İÇİNDEKİLER", 12, True, sonra=12); icindekiler()

# ================= ÖZ / ABSTRACT =================
govde = d.add_section(WD_SECTION.NEW_PAGE); govde.footer.is_linked_to_previous = False; sayfa_no(govde)
ortala(BASLIK_TR, 14, True, sonra=12)
baslik("Öz", 1)
p(f"Çelik şerit üretiminde yüzey hatalarının otomatik sınıflandırılması, etiketli örneklerin az olduğu ve görüntülerin sensör gürültüsü "
  f"ile odak kaybından etkilendiği koşullarda yürütülmek zorundadır. Kuantum çekirdek yöntemlerinin bu tür kısıtlı veri koşullarında "
  f"avantaj sağlayabileceği ileri sürülmekle birlikte, bu iddia gerçek bir endüstriyel görüntü görevinde güçlü klasik taban çizgileri "
  f"ve kontrollü bozulmalarla sınanmamıştır. Bu çalışmada NEU-DET çelik yüzey hatası veri setinin 1.799 görüntüsü üzerinde doğrusal, "
  f"polinom, radyal tabanlı fonksiyon (RBF) ve ZZ öznitelik haritasına dayalı kuantum sadakat (kuantum ZZ) çekirdekli destek vektör makineleri (SVM) ile sınıf içi hata alanı "
  f"tahmini için destek vektör regresyonu (SVR) karşılaştırılmıştır. Görüntülerden yönlü gradyan histogramı (HOG) ve yerel ikili örüntü "
  f"(LBP) öznitelikleri çıkarılmış, temel bileşen analizi (PCA) ile 4, 8 ve 12 boyuta indirgenmiştir. Sınıf başına 10 ile 100 eğitim "
  f"görüntüsü kullanılan kısıtlı veri deneyi, tüm verinin 2×5 katlı çapraz doğrulaması ve beş kuantum çekirdek varyantını kapsayan bir "
  f"iyileştirme deneyi yürütülmüş; modeller temiz görüntülerle eğitilip Gauss gürültüsü ve bulanıklığının dört düzeyinde test edilmiştir. "
  f"Farklar Wilcoxon işaretli sıra ve McNemar testleriyle, Holm düzeltmesi uygulanarak değerlendirilmiştir. Klasik SVM'ler güvenilir "
  f"sonuç vermiş, PCA uygulanmamış öznitelikler üzerinde RBF çekirdeği {tr(V('RBF-tam'))} makro-F1 değerine ulaşmıştır. Sekiz kubitlik "
  f"kuantum çekirdek ({tr(V('ZZ-r2-8q'))}) doğrusal çekirdekten anlamlı biçimde üstün, aynı girdideki RBF çekirdeğinden "
  f"({tr(V('RBF-8'))}) ise küçük fakat anlamlı biçimde düşük başarım göstermiştir. Kısıtlı veri ve bozulma koşullarında kuantum çekirdek "
  f"lehine anlamlı bir üstünlük bulunmamıştır. Kubit sayısının 12'ye çıkarılması kuantum çekirdeği {tr(V('ZZ-r2-12q'))} değerine taşımış "
  f"ve aynı boyuttaki RBF ile farkı istatistiksel olarak anlamsız hale getirmiştir (p {pt(p12)}); 4'ten 16'ya kadar yapılan kubit "
  f"taramasında 14 ve 16 kubitte iki çekirdek aynı başarımı göstermiştir. IBM Kingston gürültü modeliyle yapılan simülasyonda temel "
  f"ZZ devresinin makro-F1 değeri {tr(M('full', 'f1_ideal'))} değerinden {tr(M('full', 'f1_gurultu'))} değerine düşmüş, on kat kısa "
  f"donanıma uygun devre ise gürültüye çok daha dayanıklı olmuştur. Bant genişliği ayarlanmış kuantum "
  f"çekirdeğin RBF çekirdeğine yakınsaması, gözlenen sonucun temel mekanizması olarak belirlenmiştir.", aralik=1.15)
p("**Anahtar Kelimeler:** Kuantum makine öğrenmesi, kuantum çekirdek, destek vektör makineleri, çelik yüzey hatası, NEU-DET, "
  "görüntü bozulması, kısıtlı veri", aralik=1.15, girinti=False, hiza=WD_ALIGN_PARAGRAPH.JUSTIFY)

baslik("Abstract", 1)
p(f"Automated classification of steel surface defects must operate with few labelled samples and with images degraded by sensor noise "
  f"and defocus. Quantum kernel methods have been suggested to offer advantages in such data-limited settings, yet this claim has not been "
  f"tested on a real industrial imaging task against strong classical baselines and controlled degradations. This study compares linear, "
  f"polynomial, radial basis function (RBF) and quantum ZZ fidelity kernels in support vector machine (SVM) classification and in "
  f"within-class support vector regression (SVR) of defect area on 1,799 images of the NEU-DET dataset. Histogram of oriented gradients "
  f"(HOG) and local binary pattern (LBP) features were reduced by principal component analysis (PCA) to 4, 8 and 12 dimensions. A "
  f"limited-data experiment with 10 to 100 training images per class, a 2×5-fold cross-validation on the full dataset and an "
  f"improvement experiment covering five quantum kernel variants were conducted; models trained on clean images were tested under four "
  f"levels of Gaussian noise and blur. Differences were assessed with Wilcoxon signed-rank and McNemar tests with Holm correction. Classical "
  f"SVMs proved reliable, with the RBF kernel on the full feature set reaching a macro-F1 of {V('RBF-tam'):.3f}. The 8-qubit quantum kernel "
  f"({V('ZZ-r2-8q'):.3f}) significantly outperformed the linear kernel but was slightly and significantly worse than the RBF kernel on the "
  f"same input ({V('RBF-8'):.3f}). No significant quantum advantage was found under limited data or degradation. Increasing the number "
  f"of qubits to 12 raised the quantum kernel to {V('ZZ-r2-12q'):.3f} and made its difference from the equally sized RBF kernel "
  f"non-significant (p = {p12:.3f}); in a scan from 4 to 16 qubits both kernels performed equally at 14 and 16 qubits. Under the "
  f"IBM Kingston noise model the macro-F1 of the standard ZZ circuit dropped from {M('full', 'f1_ideal'):.3f} to "
  f"{M('full', 'f1_gurultu'):.3f}, whereas a ten times shorter hardware-efficient circuit proved far more robust. The convergence of the bandwidth-tuned quantum kernel towards the RBF kernel is identified as the "
  f"mechanism behind the result.", aralik=1.15, italik=False)
p("**Keywords:** Quantum machine learning, quantum kernel, support vector machines, steel surface defect, NEU-DET, image degradation, "
  "limited data", aralik=1.15, girinti=False)

# ================= 1. GİRİŞ =================
baslik("1. Giriş", 1).paragraph_format.page_break_before = True
p(f"Sıcak haddelenmiş çelik şeritlerde çatlak ağı, kalıntı, leke, oyuk, hadde pulu ve çizik gibi yüzey hataları ürün kalitesini doğrudan "
  f"etkiler ve bu hataların görüntü tabanlı otomatik denetimi uzun süredir çalışılan bir konudur {a('tang')}. NEU yüzey hatası veri seti "
  f"{a('song', 'he')} bu alanda yaygın kullanılan bir kıyas verisidir. Endüstriyel uygulamada iki güçlük öne çıkmaktadır. Birincisi, yeni "
  f"bir üretim hattı ya da yeni bir hata türü için etiketli örnek sayısı sınırlıdır. İkincisi, kamera görüntüleri sensör gürültüsü ve "
  f"odak kaybı nedeniyle eğitimde görülen görüntülerden farklılaşabilir {a('tang')}.")
p(f"Destek vektör makineleri (SVM) yapısal risk en aza indirgeme ilkesine dayanır ve küçük örneklemlerde iyi genelleme yapabilen "
  f"yöntemler arasında kabul edilir {a('cortes')}; aynı ilke destek vektör regresyonu (SVR) ile sürekli hedeflere genişletilmiştir "
  f"{a('drucker')}. SVM'nin başarımı büyük ölçüde çekirdek fonksiyonunun seçimine bağlıdır. Kuantum çekirdek yöntemleri, veriyi "
  f"parametreli bir kuantum devresiyle üstel boyutlu bir Hilbert uzayına gömer ve iki kuantum durumu arasındaki örtüşmeyi çekirdek "
  f"değeri olarak kullanır {a('havlicek', 'schuld')}. Bu alanda en yaygın kullanılan gömme, ZZ öznitelik haritasıdır: her öznitelik bir "
  f"kubite tek kubitlik Z dönüşü olarak, her öznitelik çifti ise iki kubit arasında ZZ etkileşimi biçiminde ortak bir faz olarak "
  f"yazılır ve bu ikili terimler kubitler arasında dolanıklık oluşturur {a('havlicek')}. Bu çalışmada \"kuantum ZZ çekirdeği\" "
  f"ifadesi, bu harita ile elde edilen durumların sadakatine dayalı çekirdeği belirtmektedir. Bu yaklaşımın klasik olarak hesaplanması zor öznitelik uzaylarına erişebileceği "
  f"ve özellikle az veride avantaj sağlayabileceği ileri sürülmüştür. Öte yandan Huang ve arkadaşları {a('huang')}, klasik verinin "
  f"çoğu durumda klasik modellerce de iyi öğrenilebildiğini ve kuantum avantajının verinin özel bir yapı taşımasına bağlı olduğunu "
  f"göstermiştir.")
p("Bu çalışmada kuantum ve klasik çekirdekli SVM ile SVR, NEU-DET veri setinde kısıtlı veri ve kontrollü görüntü bozulması koşullarında "
  "karşılaştırılmıştır. Çalışma aşağıdaki araştırma sorularını yanıtlamayı amaçlamaktadır:")
madde("**AS1.** Kısıtlı eğitim verisinde kuantum ZZ çekirdekli SVM, hiperparametreleri ayarlanmış klasik çekirdeklerden (doğrusal, polinom, RBF) daha yüksek sınıflandırma başarımı gösterir mi?")
madde("**AS2.** Temiz görüntülerle eğitilen modeller test sırasında gürültü ve bulanıklıkla karşılaştığında, kuantum çekirdek daha dayanıklı mıdır?")
madde("**AS3.** Sınıf içinde kutu tabanlı hata kapsama oranını tahmin eden SVR'de kuantum çekirdek, sınıf ortalaması tabanını ve RBF çekirdeğini geçer mi?")
madde("**AS4.** Bant genişliği ayarlanmış kuantum çekirdek RBF çekirdeğinden ne ölçüde farklıdır ve devre tasarımındaki değişikliklerle iyileştirilebilir mi?")
p("Çalışmanın katkıları şöyle özetlenebilir: (i) NEU-DET verisinde kuantum çekirdekli SVM ve SVR'nin, kontrollü görüntü bozulması altında "
  "klasik çekirdeklerle eşleştirilmiş istatistiksel testlerle karşılaştırılması; (ii) kısıtlı veri, tam veri ve beş kuantum çekirdek "
  "varyantını kapsayan, tamamen yeniden üretilebilir bir deney düzeni; (iii) olumsuz sonucun mekanizmasının çekirdek hizalaması ve bant "
  "genişliği analiziyle açıklanması ve kuantum çekirdeğin hangi koşulda RBF ile eşdeğer başarıma ulaştığının gösterilmesi. Makalenin "
  "geri kalanında Bölüm 2'de ilgili çalışmalar, Bölüm 3'te veri ve yöntem, Bölüm 4'te bulgular, Bölüm 5'te tartışma ve Bölüm 6'da "
  "sonuçlar sunulmaktadır.")

# ================= 2. İLGİLİ ÇALIŞMALAR =================
baslik("2. İlgili Çalışmalar", 1)
baslik("2.1. Çelik Yüzey Hatası Sınıflandırması", 2)
p(f"Çelik yüzey hatası denetimine ilişkin geniş bir derlemede, görüntü ön işleme, ilgi bölgesi tespiti, öznitelik çıkarımı ve "
  f"sınıflandırma adımlarından oluşan klasik makine görmesi hatları ile derin öğrenme yöntemleri birlikte ele alınmış; küçük örneklem "
  f"ve gerçek zamanlılık açık sorunlar olarak vurgulanmıştır {a('tang')}. Song ve Yan {a('song')}, NEU veri setini tanıtırken gürültüye "
  f"dayanıklı tamamlanmış yerel ikili örüntüler önermiş ve doku tabanlı özniteliklerin bu görevdeki önemini göstermiştir. He ve "
  f"arkadaşları {a('he')} ise sınırlayıcı kutu etiketlerini içeren NEU-DET sürümünü yayımlayarak çok katmanlı öznitelik birleştirmeye "
  f"dayalı uçtan uca bir tespit ağı sunmuştur. Bu çalışmalarda sınıflandırma başarımı yüksek olmakla birlikte, kısıtlı veri ve test "
  f"zamanı bozulmaları sistematik olarak birlikte incelenmemiştir.")
baslik("2.2. Kuantum Çekirdek Yöntemleri", 2)
p(f"Havlíček ve arkadaşları {a('havlicek')}, ZZ öznitelik haritasıyla tanımlanan kuantum çekirdekli SVM'yi önermiş, Schuld ve Killoran "
  f"{a('schuld')} ise kuantum devresiyle veri gömmeyi çekirdek yöntemleri çerçevesinde formüle etmiştir. Sonraki teorik çalışmalar, bu "
  f"yöntemlerin pratik sınırlarını ortaya koymuştur. Huang ve arkadaşları {a('huang')}, kuantum ve klasik çekirdekler arasındaki "
  f"geometrik farkı ölçen bir test önermiş ve projeksiyonlu kuantum çekirdeği (PQK) tanıtmıştır. Shaydulin ve Wild {a('shaydulin')}, "
  f"girdi ölçeğini belirleyen bant genişliği hiperparametresi ayarlanmadığında kuantum çekirdeklerin kubit sayısı arttıkça "
  f"genelleyemediğini göstermiştir. Thanasilp ve arkadaşları {a('thanasilp')}, ifade gücü yüksek gömmeler, global ölçümler, dolanıklık ve "
  f"donanım gürültüsünün çekirdek değerlerini üstel olarak yoğunlaştırabileceğini kanıtlamıştır.")
baslik("2.3. Kuantum Çekirdeklerin Kıyaslanması ve Dayanıklılık", 2)
p(f"Schnabel ve Roth {a('schnabel')}, 64 veri seti üzerinde sınıflandırma ve regresyon görevlerinde çok sayıda kuantum çekirdek "
  f"yapılandırmasını sistematik olarak karşılaştırmış ve kuantum çekirdeklerin klasik çekirdeklerle benzer başarım gösterdiğini "
  f"bildirmiştir; ancak bu kıyaslama görüntü verisi içermemektedir. Flórez-Ablan ve arkadaşları {a('florez')}, bant genişliği en iyi "
  f"değerine ayarlandığında kuantum çekirdeklerin RBF çekirdeğine ve onun düşük dereceli Taylor açılımına çok benzediğini, bunun da "
  f"kuantum avantajını ortadan kaldırabileceğini göstermiştir. Bowles ve arkadaşları {a('bowles')}, 12 yaygın kuantum modelini 160 veri "
  f"setinde test etmiş, hazır klasik modellerin genellikle kuantum modelleri geçtiğini ve dolanıklığın kaldırılmasının çoğu zaman "
  f"başarımı düşürmediğini raporlamıştır.")
p(f"Uygulama tarafında Beaulieu ve arkadaşları {a('beaulieu')}, kuantum çekirdekleri gerçek üretim hatası görüntülerinde denemiştir. "
  f"Kuantum çekirdeklerin gürültüye dayanıklılığı ise genellikle girdi öznitelik vektörüne eklenen sentetik Gauss gürültüsüyle "
  f"incelenmiştir {a('herrero')}. Görüntü sınıflandırıcılarının bozulmalara dayanıklılığını ölçmek için kullanılan yerleşik yaklaşım, "
  f"modelin temiz veriyle eğitilip bozulmuş test görüntüleriyle değerlendirilmesidir {a('hendrycks')}; bu protokolün kuantum "
  f"çekirdeklere uygulandığı bir çalışmaya rastlanmamıştır.")
baslik("2.4. Araştırma Boşluğu ve Çalışmanın Konumu", 2)
p(f"Yukarıda özetlenen literatür birlikte değerlendirildiğinde üç eksiklik belirginleşmektedir. İlk olarak, NEU-DET veri setinde kuantum "
  f"çekirdekli SVM veya SVR kullanan bir çalışmaya rastlanmamıştır; mevcut kuantum çekirdek kıyaslamaları ağırlıklı olarak tablo "
  f"verisi ya da sentetik veri üzerinde yürütülmüştür {a('schnabel', 'bowles')}. İkinci olarak, kuantum ve klasik çekirdekleri görüntü "
  f"düzeyinde uygulanan kontrollü bozulmalar altında, aynı test örnekleri üzerinde eşleştirilmiş istatistiksel testlerle karşılaştıran "
  f"bir çalışma bulunmamaktadır. Üçüncü olarak, endüstriyel görüntülerde sınıflandırmanın yanında hata büyüklüğünü kestiren regresyon "
  f"görevinin kuantum çekirdeklerle ele alınmadığı görülmektedir. Flórez-Ablan ve arkadaşlarının {a('florez')} bulgusu göz önüne "
  f"alındığında, bu çalışma kuantum çekirdeğin üstünlüğünü varsayan bir tasarım yerine, güçlü klasik taban çizgileriyle dengeli bir "
  f"karşılaştırma ve iki çekirdek arasındaki benzerliğin doğrudan ölçümü olarak kurgulanmıştır.")

# ================= 3. MATERYAL VE YÖNTEM =================
baslik("3. Materyal ve Yöntem", 1)
baslik("3.1. Veri Seti", 2)
p(f"NEU-DET veri seti, Northeastern University tarafından yayımlanan sıcak haddelenmiş çelik şerit görüntülerinden oluşmaktadır "
  f"{a('song', 'he')}. Veri seti altı hata sınıfında sınıf başına 300 adet, 200×200 piksel boyutunda gri düzeyli görüntü ve her "
  f"görüntüdeki hata bölgelerini gösteren sınırlayıcı kutu etiketleri içermektedir. MD5 özet değerleriyle yapılan kontrolde piksel "
  f"düzeyinde birebir aynı olan bir görüntü (patches_105) tespit edilmiş ve çıkarılmış, analizlerde 1.799 görüntü kullanılmıştır. "
  f"Regresyon hedefi, görüntüdeki tüm hata kutularının birleşim alanının görüntü alanına oranı olarak tanımlanmıştır ve bu çalışmada "
  f"kutu tabanlı hata kapsama oranı olarak adlandırılmaktadır. Veri seti piksel düzeyinde hata maskesi içermediği için hedef, hatanın "
  f"gerçek alanını değil, onu çevreleyen dikdörtgenlerin kapladığı alanı ölçmektedir. İnce ve çapraz uzanan hatalarda (ör. çizik) "
  f"kutu, hata piksellerinden belirgin biçimde büyük olabilir; bu nedenle hedef, hatanın görüntüdeki yayılımını gösteren bir "
  f"vekil ölçü olarak yorumlanmalıdır. Sınıf dağılımı ve "
  f"hedef değişkenin istatistikleri Tablo 1'de, örnek görüntüler Şekil 1'de verilmiştir.")
ds = veri.groupby("sinif").agg(n=("ad", "size"), ort=("alan", "mean"), ss=("alan", "std"), mn=("alan", "min"), mx=("alan", "max"))
ad_tr = {"crazing": "Crazing (çatlak ağı)", "inclusion": "Inclusion (kalıntı)", "patches": "Patches (leke)",
         "pitted_surface": "Pitted surface (oyuklu yüzey)", "rolled-in_scale": "Rolled-in scale (hadde pulu)", "scratches": "Scratches (çizik)"}
tablo("Veri setinin sınıf dağılımı ve regresyon hedefinin (kutu tabanlı hata kapsama oranı) istatistikleri",
      [[ad_tr[c], int(x.n), tr(x.ort, 2), tr(x.ss, 2), f"{tr(x.mn, 2)}–{tr(x.mx, 2)}"] for c, x in ds.iterrows()],
      ["Sınıf", "Görüntü sayısı", "Ortalama", "Standart sapma", "Aralık"], genislik=[5.2, 2.6, 2.4, 2.8, 2.6])
sekil("s02_ornekler_bozulmalar.png", "(a) Her hata sınıfından örnek görüntüler. (b) Bir scratches görüntüsü üzerinde test aşamasında "
      "uygulanan dokuz koşul: temiz görüntü, dört düzey Gauss gürültüsü (G) ve dört düzey Gauss bulanıklığı (B).")

baslik("3.2. Öznitelik Çıkarımı ve Boyut İndirgeme", 2)
p(f"Her görüntüden iki tamamlayıcı öznitelik ailesi çıkarılmıştır. Yönlü gradyan histogramı (HOG) {a('dalal')}, görüntü 64×64 piksele "
  f"küçültüldükten sonra 9 yön, 16×16 piksellik hücreler ve 2×2 hücrelik bloklarla hesaplanmış ve 324 boyutlu bir vektör elde edilmiştir. "
  f"HOG, hatanın kenar ve biçim bilgisini temsil etmektedir. Yerel ikili örüntü (LBP) {a('ojala')} özgün çözünürlükte P = 8 komşu, R = 1 "
  f"yarıçap ve tekdüze (uniform) kodlamayla hesaplanmış ve 10 kutulu normalize bir histograma dönüştürülmüştür. LBP, yüzeyin doku "
  f"bilgisini temsil etmektedir. Birleştirilen öznitelik vektörü 334 boyutludur.")
p("Kuantum devresinde her öznitelik bir kubite kodlandığından, standartlaştırılmış öznitelikler PCA ile 4, 8 veya 12 bileşene "
  "indirgenmiş ve her bileşen [−1, 1] aralığına ölçeklenmiştir. Test örneklerinde bu aralığın dışına taşan değerler [−1,5; 1,5] "
  "aralığına kırpılmıştır. Karşılaştırmanın adil olması için klasik çekirdekler de aynı PCA girdisini kullanmış, PCA uygulanmamış 334 "
  "boyutlu öznitelikler üzerinde eğitilen RBF çekirdekli SVM yalnızca üst referans olarak raporlanmıştır. Standartlaştırma, PCA ve "
  "ölçekleme parametreleri her bölmede yalnızca eğitim kümesinden öğrenilmiştir.")

baslik("3.3. Görüntü Bozulmaları", 2)
p(f"Bozulmalar yalnızca test görüntülerine uygulanmıştır. Bu protokol, temiz verilerle eğitilen bir modelin sahada bozulmuş görüntülerle "
  f"karşılaşması durumunu modellemektedir {a('hendrycks')}. Gauss gürültüsü 0–255 gri düzey ölçeğinde σ ∈ {{5, 10, 20, 30}}, Gauss "
  f"bulanıklığı ise σ ∈ {{0,5; 1; 1,5; 2}} piksel standart sapmayla dört düzeyde uygulanmıştır. Her görüntü ve koşul çifti için rastgele "
  f"sayı üreteci sabit bir tohumla başlatılmış, böylece tüm çekirdekler birebir aynı bozulmuş görüntülerle test edilmiştir.")

baslik("3.4. Çekirdek Fonksiyonları", 2)
p(f"Karşılaştırılan çekirdekler Tablo 2'de özetlenmiştir. ZZ öznitelik haritası {a('havlicek')} her kubite Hadamard kapısı uyguladıktan "
  f"sonra, i. kubite xᵢ ve her (i, j) kubit çiftine (π − xᵢ)(π − xⱼ) açısıyla faz veren köşegen bir dönüşüm U_Φ(x) uygular; bu blok "
  f"iki kez tekrarlanır. Girdi, kuantum çekirdeğin bant genişliği b ile ölçeklenir ve çekirdek değeri iki durumun sadakati (__fidelity__) "
  f"olarak, durumların örtüşmesinin karesiyle hesaplanır. Projeksiyonlu kuantum çekirdekte (PQK) {a('huang')} her kubitin indirgenmiş durumu "
  f"⟨X⟩, ⟨Y⟩ ve ⟨Z⟩ beklenen değerleriyle temsil edilir ve bu değerler üzerinde bir RBF çekirdeği tanımlanır.")
tablo("Karşılaştırılan çekirdek fonksiyonları ve ayarlanan hiperparametreler",
      [["Doğrusal", "K(x, x′) = xᵀx′", "C"],
       ["Polinom", "K(x, x′) = (γ xᵀx′ + 1)ᵈ", "C, d"],
       ["RBF", "K(x, x′) = exp(−γ ‖x − x′‖²)", "C, γ"],
       ["Kuantum ZZ (sadakat)", "K(x, x′) = |⟨φ(bx) | φ(bx′)⟩|², |φ(x)⟩ = [U_Φ(x) H^⊗q]² |0⟩^⊗q", "C, b"],
       ["Kuantum Z (dolanıksız)", "ZZ ile aynı, çift terimleri olmadan", "C, b"],
       ["Projeksiyonlu kuantum (PQK)", "K(x, x′) = exp(−γ Σᵢ ‖ρᵢ(x) − ρᵢ(x′)‖²)", "C, b, γ"]],
      ["Çekirdek", "Tanım", "Parametreler"], genislik=[4.2, 8.8, 2.6], sola=(0, 1),
      not_="Not: q kubit sayısını, b bant genişliğini, ρᵢ i. kubitin indirgenmiş yoğunluk matrisini göstermektedir.")

baslik("3.5. Model Eğitimi ve Hiperparametre Seçimi", 2)
p(f"Her eğitim kümesinde hiperparametreler, 3 katlı tabakalı iç çapraz doğrulama ile ızgara araması yapılarak seçilmiştir. Seçim ölçütü "
  f"sınıflandırmada doğruluk, regresyonda ortalama mutlak hatadır. Kuantum çekirdeğin bant genişliği b, C parametresiyle birlikte aynı iç "
  f"doğrulama döngüsünde ayarlanmıştır; Shaydulin ve Wild {a('shaydulin')} bu adımın atlanmasının kuantum çekirdeğin genelleme "
  f"yeteneğini ortadan kaldırdığını göstermiştir. Seçilen yapılandırmayla model tüm eğitim kümesi üzerinde yeniden eğitilmiş ve dış test "
  f"kümesinde değerlendirilmiştir. Böylece test kümesine ait hiçbir bilgi model seçimi aşamasında kullanılmamıştır. Aranan değerler "
  f"Tablo 3'te verilmiştir.")
tablo("Hiperparametre arama ızgaraları",
      [["Doğrusal SVM", "C ∈ {0,1; 1; 10; 100}"],
       ["Polinom SVM", "C ∈ {0,1; 1; 10; 100}, d ∈ {2; 3}, γ = 1/(q·Var(x))"],
       ["RBF SVM", "C ∈ {1; 10; 100; 1000}, γ ∈ {1/(q·Var(x)); 0,1; 0,3; 1; 3}"],
       ["RBF SVM, tam öznitelik", "C ∈ {1; 10; 100}, γ ∈ {1/(334·Var(x)); 0,001; 0,01}"],
       ["Kuantum ZZ ve Z SVM", "C ∈ {1; 10; 100; 1000}, b ∈ {0,005; 0,01; 0,025; 0,05; 0,1; 0,2; 0,4; 0,8}"],
       ["PQK SVM", "Kuantum ızgarası ve γ ∈ {0,05; 0,2; 0,5; 1; 2; 5}"],
       ["SVR (tüm çekirdekler)", "İlgili SVM ızgarası ve ε ∈ {0,01; 0,05}"]],
      ["Model", "Aranan değerler"], genislik=[4.6, 11.0], sola=(0, 1))

baslik("3.6. Deney Tasarımı", 2)
p("Çalışmada beş deney yürütülmüştür (Tablo 4). Birinci deneyde (D1) her tekrarda sınıf başına 100 görüntü sabit test kümesi olarak "
  "ayrılmış, kalan havuzdan sınıf başına 10, 20, 50 ve 100 eğitim görüntüsü seçilmiştir. İkinci deneyde (D2) 1.799 görüntünün tamamı "
  "2×5 katlı tabakalı çapraz doğrulamayla değerlendirilmiştir. Üçüncü deney (D3), kuantum çekirdeğin devre tasarımındaki değişikliklerle "
  "iyileştirilip iyileştirilemeyeceğini sınamak amacıyla D2 ile aynı katlar üzerinde yürütülmüştür. Dördüncü deneyde (D4) PCA "
  "sıkıştırmasının etkisini ayırmak için kubit sayısı, dolayısıyla PCA boyutu, 4'ten 16'ya kadar ikişer artırılmış ve her boyutta ZZ "
  "çekirdeği aynı boyuttaki RBF çekirdeğiyle D2 katları üzerinde karşılaştırılmıştır. D4, D5'te tanımlanan donanıma uygun ZZ "
  "haritasıyla da tekrarlanmıştır. Beşinci deneyde (D5) gerçek kuantum donanımında "
  "karşılaşılacak hataların etkisi, IBM Kingston (Heron r2, 156 kubit) işlemcisinin kalibrasyon verisinden kurulan gürültü modeliyle "
  "simüle edilmiştir. D5'te her tekrarda sınıf başına 20 eğitim ve 20 test görüntüsü (toplam 240) rastgele seçilmiş, 8 kubitlik "
  "çekirdek matrisleri üç biçimde hesaplanmıştır: kesin durum vektörüyle (ideal), yalnız 4.000 ölçümlük örnekleme hatasıyla ve "
  "cihazın kapı, eşevrelilik ve okuma hatalarını içeren gürültü modeliyle (Qiskit Aer, yoğunluk matrisi yöntemi, 4.000 ölçüm). Çekirdek "
  "değeri, U(x) devresinin ardından U(x')† devresi uygulanarak sıfır durumunun ölçülme olasılığı olarak elde edilmiştir. Devreler cihazın "
  "toplam iki kubitlik kapı ve okuma hatası en düşük, doğrusal bağlı 8 kubitine yerleştirilmiştir. Çalışmanın temel ZZ haritası (tüm kubit "
  "çiftleri arasında etkileşim) bu doğrusal bağlantıda takas kapıları gerektirdiğinden, yalnız komşu kubitleri etkileştiren donanıma "
  "uygun bir ZZ haritası da aynı koşullarda değerlendirilmiştir. Hiperparametreler ideal çekirdekte iç doğrulamayla seçilmiş ve gürültülü "
  "çekirdeklerde değiştirilmeden kullanılmıştır. SVR, her hata sınıfı için ayrı "
  "eğitilmiş ve sınıf içindeki alan oranı farklılıklarını tahmin etmesi beklenmiştir.")
tablo("Deney tasarımının özeti",
      [["D1: Kısıtlı veri", "Sınıf başına 100 test; 10, 20, 50, 100 eğitim", "10 tekrar × 4 eğitim boyutu × 2 PCA boyutu × 4 çekirdek × 9 test koşulu", "SVM, SVR"],
       ["D2: Tam veri", "2×5 katlı tabakalı çapraz doğrulama (≈1.439 eğitim, 360 test)", "10 kat × 2 PCA boyutu × 4 çekirdek × 9 test koşulu", "SVM, SVR"],
       ["D3: Kuantum varyantları", "D2 ile aynı katlar", "10 kat × 5 kuantum varyantı ve 5 klasik model × 5 test koşulu", "SVM"],
       ["D4: Kubit sayısı", "D2 ile aynı katlar", "10 kat × 7 kubit sayısı (4–16) × 3 çekirdek (RBF, ZZ, donanıma uygun ZZ) × 4 test koşulu", "SVM"],
       ["D5: Donanım gürültüsü", "Sınıf başına 20 eğitim, 20 test (240 görüntü)", "10 tekrar × 2 devre × 3 çekirdek hesabı (ideal, ölçüm, cihaz gürültüsü)", "SVM"]],
      ["Deney", "Veri bölmesi", "Kapsam", "Görev"], genislik=[3.3, 5.0, 5.9, 1.6], sola=(0, 1, 2))
p(f"Toplamda D1'de {len(s):,} sınıflandırma ve {len(r):,} regresyon değerlendirmesi, D2'de {len(ts):,} sınıflandırma ve D3'te {len(iy):,} "
  f"sınıflandırma değerlendirmesi yapılmıştır. D4'te {len(kt) + len(kl) // 2:,} değerlendirme yapılmış, D5'te ise "
  f"{int(dn.devre.sum()):,} kuantum devresi gürültü modeliyle simüle edilmiştir.".replace(",", "."))

baslik("3.7. Değerlendirme Ölçütleri ve İstatistiksel Analiz", 2)
p(f"Sınıflandırma başarımı, altı sınıfın F1 değerlerinin aritmetik ortalaması olan makro-F1 ile ölçülmüştür. Regresyonda ortalama mutlak "
  f"hata (MAE) ve gerçek ile tahmin edilen değerler arasındaki Spearman sıra korelasyonu (ρ) raporlanmıştır. Regresyon taban çizgisi, "
  f"ilgili sınıfın eğitim örneklerinin ortalama alan oranını tahmin olarak veren modeldir.")
p(f"İki çekirdeğin aynı tekrar veya kat üzerindeki skorları Wilcoxon işaretli sıra testiyle {a('wilcoxon', 'demsar')} karşılaştırılmıştır. "
  f"Aynı test örnekleri üzerindeki tahmin farklılıkları, yalnızca bir modelin doğru sınıflandırdığı örnek sayıları üzerinden kesin binom "
  f"biçimli McNemar testiyle {a('dietterich')} sınanmıştır. Çoklu karşılaştırmalarda birinci tür hata oranı Holm yöntemiyle {a('holm')} "
  f"düzeltilmiştir. Kuantum ve RBF çekirdek matrislerinin benzerliği merkezlenmiş çekirdek hizalaması (CKA) ile {a('kornblith')} "
  f"ölçülmüştür. Anlamlılık düzeyi α = 0,05 olarak alınmıştır.")

baslik("3.8. Uygulama Ayrıntıları", 2)
p(f"Deneyler Python 3.12 ortamında scikit-learn 1.10 {a('pedregosa')}, Qiskit 2.6 ve qiskit-machine-learning 0.9 {a('qiskit')} "
  f"kütüphaneleriyle gerçekleştirilmiştir. Kuantum çekirdekler gürültüsüz durum vektörü simülasyonuyla tam olarak hesaplanmıştır. D3'te "
  f"aynı devreler, Qiskit sonuçlarıyla 10⁻¹⁴ duyarlılıkla doğrulanmış vektörleştirilmiş bir NumPy uygulamasıyla hesaplanmıştır. Tüm "
  f"deneyler 20 çekirdekli bir dizüstü bilgisayarda, grafik işlemci ya da kuantum donanımı kullanılmadan yaklaşık 1,5 saatte "
  f"tamamlanmıştır. Tüm rastgele bölmeler tekrar veya kat numarasıyla tohumlanmıştır.")

# ================= 4. BULGULAR =================
baslik("4. Bulgular", 1)
baslik("4.1. Kısıtlı Veride Sınıflandırma (D1)", 2)
satir = []
for q in ["4", "8"]:
    for c, ad in [("dogrusal", "Doğrusal"), ("polinom", "Polinom"), ("rbf", "RBF"), ("kuantum", "Kuantum ZZ")]:
        satir.append([f"PCA-{q}", ad] + [f"{tr(F(q, n, c))} ± {tr(SD(q, n, c))}" for n in [10, 20, 50, 100]])
satir.append(["Tam (334)", "RBF"] + [f"{tr(F('tam', n, 'rbf'))} ± {tr(SD('tam', n, 'rbf'))}" for n in [10, 20, 50, 100]])
tablo("D1 deneyinde temiz test kümesi üzerinde makro-F1 değerleri (10 tekrar, ortalama ± standart sapma)",
      satir, ["Girdi", "Çekirdek", "n = 10", "n = 20", "n = 50", "n = 100"], sola=(0, 1), genislik=[2.2, 2.6, 2.7, 2.7, 2.7, 2.7],
      not_="Not: n, sınıf başına eğitim görüntüsü sayısıdır. Son satır PCA uygulanmamış özniteliklerle elde edilen üst referanstır.")
fark_rbf = wt[wt.karsi == "rbf"].fark_ort.mean(); fark_dog = wt[wt.karsi == "dogrusal"].fark_ort.mean(); fark_pol = wt[wt.karsi == "polinom"].fark_ort.mean()
p(f"Tablo 5 ve Şekil 2'de görüldüğü üzere tüm çekirdeklerin başarımı eğitim verisi arttıkça yükselmiş, 8 boyutlu girdi 4 boyutlu "
  f"girdiden belirgin biçimde daha iyi sonuç vermiştir. Tüm koşulların ortalamasında kuantum çekirdek, doğrusal çekirdeği {tr(fark_dog)}, "
  f"polinom çekirdeği {tr(fark_pol)} makro-F1 farkla geçmiş, RBF çekirdeğinin ise {tr(-fark_rbf)} gerisinde kalmıştır. Kuantum "
  f"çekirdeğin üstünlük göstermesi beklenen en az veri koşulunda (n = 10) dahi RBF önde yer almıştır. Bu koşulda PCA-8 girdisinde "
  f"yalnızca kuantum çekirdeğin doğru sınıflandırdığı örnek sayısı {int(mc_t.loc[('8', 10), 'b'])}, yalnızca RBF çekirdeğinin doğru "
  f"sınıflandırdığı örnek sayısı {int(mc_t.loc[('8', 10), 'c'])} olarak bulunmuştur. D1'deki 216 Wilcoxon karşılaştırmasının hiçbiri "
  f"Holm düzeltmesinden sonra anlamlı çıkmamıştır. Birleştirilmiş McNemar testlerinde ise {n_rbf_iyi} koşulda RBF, {n_q_iyi} koşulda "
  f"kuantum çekirdek anlamlı olarak üstün bulunmuştur.")
sekil("s03_ogrenme_egrisi.png", "Sınıf başına eğitim örneği sayısına göre makro-F1 (D1, temiz test): (a) PCA-4, (b) PCA-8. Kalın gri "
      "çizgi PCA uygulanmamış RBF referansını, hata çubukları 10 tekrar üzerinden %95 güven aralığını göstermektedir.")
sekil("s06_fark_ormani.png", "Kuantum ZZ çekirdeği ile klasik çekirdekler arasındaki eşleştirilmiş makro-F1 farkının ortalaması ve %95 "
      "güven aralığı (D1, temiz test): (a) PCA-4, (b) PCA-8. Sıfırın sağındaki değerler kuantum çekirdeğin lehinedir.")
p("Şekil 3'teki eşleştirilmiş farklar bu tabloyu özetlemektedir. Doğrusal ve polinom çekirdeklere karşı farklar çoğunlukla sıfırın "
  "sağında yer alırken, RBF çekirdeğine karşı farklar tüm eğitim boyutlarında sıfırın solunda ya da sıfır çevresindedir.")

baslik("4.2. Tam Veriyle Sınıflandırma (D2)", 2)
satir = []
for q in ["4", "8", "tam"]:
    for c, ad in [("dogrusal", "Doğrusal"), ("polinom", "Polinom"), ("rbf", "RBF"), ("kuantum", "Kuantum ZZ")]:
        if (q, c, "temiz") in tf.index:
            satir.append([("Tam (334)" if q == "tam" else f"PCA-{q}"), ad, f"{tr(tf.loc[(q, c, 'temiz'), 'mean'])} ± {tr(tf.loc[(q, c, 'temiz'), 'std'])}",
                          tr(tf.loc[(q, c, "gurultu5"), "mean"]), tr(tf.loc[(q, c, "gurultu10"), "mean"]),
                          tr(tf.loc[(q, c, "bulanik0.5"), "mean"]), tr(tf.loc[(q, c, "bulanik1"), "mean"])])
tablo("D2 deneyinde (tam veri, 2×5 katlı çapraz doğrulama) temiz ve bozulmuş test koşullarında makro-F1 değerleri", satir,
      ["Girdi", "Çekirdek", "Temiz", "G, σ = 5", "G, σ = 10", "B, σ = 0,5", "B, σ = 1"], sola=(0, 1),
      genislik=[2.2, 2.4, 2.8, 1.9, 1.9, 2.1, 1.9],
      not_="Not: Değerler 10 katın ortalamasıdır; temiz test sütununda standart sapma da verilmiştir. G: Gauss gürültüsü, B: Gauss bulanıklığı.")
p(f"Tam veriyle elde edilen sonuçlar (Tablo 6) kısıtlı veri deneyindeki örüntüyü doğrulamıştır. PCA-8 girdisinde kuantum çekirdek, "
  f"doğrusal çekirdeği 10 katın {int((w8.kuantum > w8.dogrusal).sum())}'unda geçmiştir (Wilcoxon p {pt(p_qd)}). RBF çekirdeğine göre "
  f"ise küçük fakat anlamlı bir farkla geride kalmıştır (Wilcoxon p {pt(p_qr)}). McNemar testinde yalnızca kuantum çekirdeğin doğru "
  f"sınıflandırdığı {b8}, yalnızca RBF çekirdeğinin doğru sınıflandırdığı {c8} örnek bulunmuştur (p {pt(p_mc8)}). PCA uygulanmamış "
  f"öznitelikler üzerindeki RBF çekirdeği {tr(tf.loc[('tam', 'rbf', 'temiz'), 'mean'])} makro-F1 ile en yüksek başarımı göstermiştir. "
  f"Karışıklık matrisleri (Şekil 4) ve sınıf bazında F1 değerleri (Şekil 5), kuantum çekirdeğin hata örüntüsünün aynı girdideki RBF "
  f"çekirdeğiyle büyük ölçüde örtüştüğünü göstermektedir. Sınıflandırma güçlüğü çekirdekten çok sınıfa bağlıdır; inclusion, patches ve "
  f"pitted surface sınıflarında karışma daha sık gözlenmiştir.")
sekil("s10_karisiklik.png", "Normalize karışıklık matrisleri (D2, temiz test, 10 katın birleşimi, %): (a) PCA uygulanmamış RBF, "
      "(b) PCA-8 RBF, (c) PCA-8 kuantum ZZ. Cr: crazing, In: inclusion, Pa: patches, PS: pitted surface, RS: rolled-in scale, Sc: scratches.")
sekil("s11_sinif_f1.png", "Sınıf bazında F1 değerleri (D2, temiz test). Desenler modelleri ayırt etmektedir.")

baslik("4.3. Bozulmaya Dayanıklılık", 2)
p(f"Hafif düzeydeki bozulmalar bile HOG ve LBP özniteliklerine dayanan tüm modellerin başarımını belirgin biçimde düşürmüştür (Şekil 6). "
  f"Sınıf başına 100 eğitim görüntüsüyle PCA-8 girdisinde kuantum çekirdeğin makro-F1 değeri temiz testte {tr(F('8', 100, 'kuantum'))} "
  f"iken σ = 5 gürültüde {tr(F('8', 100, 'kuantum', 'gurultu5'))}, σ = 1 bulanıklıkta {tr(F('8', 100, 'kuantum', 'bulanik1'))} "
  f"olmuştur. Temiz teste göre göreli düşüş, {len(dw)} karşılaştırmanın {oz['dusus_kuantum_daha_az']} tanesinde kuantum çekirdekte "
  f"RBF çekirdeğinden daha küçük çıkmış, ancak Holm düzeltmesinden sonra bu farkların {oz['dusus_holm_anlamli']} tanesi anlamlı "
  f"bulunmuştur. Şekil 7'deki göreli düşüş değerlerinin çekirdekler arasında neredeyse aynı olması, dayanıklılığı belirleyen etkenin "
  f"çekirdek değil öznitelik katmanı olduğuna işaret etmektedir. R = 1 yarıçaplı LBP piksel düzeyindeki gürültüye, HOG ise kenarların "
  f"yumuşamasına duyarlıdır. Güçlü bozulmalarda PCA uygulanmamış RBF çekirdeğinin PCA-8 modellerinin altına düşmesi, az sayıda temel "
  f"bileşenin bir ölçüde gürültü süzgeci işlevi gördüğünü düşündürmektedir.")
sekil("s04_bozulma_egrileri.png", "Test bozulmasının düzeyine göre makro-F1 (D1, PCA-8): (a) gürültü, n = 20; (b) bulanıklık, n = 20; "
      "(c) gürültü, n = 100; (d) bulanıklık, n = 100. Modeller temiz görüntülerle eğitilmiştir.")
sekil("s05_dusus_isi_haritasi.png", "Temiz teste göre makro-F1'deki göreli düşüş (%) (D1, PCA-8, n = 100). G: Gauss gürültüsü, "
      "B: Gauss bulanıklığı.")

baslik("4.4. Sınıf İçi Regresyon", 2)
satir = []
for n in [10, 20, 50, 100]:
    b_ = rm.loc[("8", n, "temiz", "rbf"), "mae_taban"]
    satir.append([f"D1, n = {n}", tr(b_), tr(rm.loc[("8", n, "temiz", "kuantum"), "mae"]), tr(rm.loc[("8", n, "temiz", "rbf"), "mae"]),
                  tr(rm.loc[("tam", n, "temiz", "rbf"), "mae"]), tr(rm.loc[("8", n, "temiz", "kuantum"), "spearman"], 2),
                  tr(rm.loc[("8", n, "temiz", "rbf"), "spearman"], 2)])
satir.append(["D2, tam veri", tr(tm.loc[("8", "rbf"), "mae_taban"]), tr(tm.loc[("8", "kuantum"), "mae"]), tr(tm.loc[("8", "rbf"), "mae"]),
              "–", tr(tm.loc[("8", "kuantum"), "spearman"], 2), tr(tm.loc[("8", "rbf"), "spearman"], 2)])
tablo("Sınıf içi SVR sonuçları (temiz test, PCA-8, altı sınıfın ortalaması)", satir,
      ["Deney", "MAE taban", "MAE kuantum", "MAE RBF", "MAE RBF (tam)", "ρ kuantum", "ρ RBF"], sola=(0,),
      genislik=[2.8, 2.0, 2.2, 2.0, 2.4, 2.0, 1.8],
      not_="Not: MAE kapsama oranı birimindedir ve düşük değer daha iyidir. Taban, sınıf ortalamasını tahmin eden modeldir.")
p(f"Sınıf başına 10 ve 20 eğitim görüntüsüyle kuantum ve polinom çekirdekli SVR'ler sınıf ortalaması tabanını geçememiş, doğrusal ve "
  f"RBF çekirdekleri sınırlı bir iyileşme sağlamıştır (Tablo 7, Şekil 8a). Eğitim verisi arttıkça tüm çekirdekler tabanı geçmiştir. Tam "
  f"veride MAE, taban modeldeki {tr(tm.loc[('8', 'rbf'), 'mae_taban'])} değerinden kuantum çekirdekte {tr(tm.loc[('8', 'kuantum'), 'mae'])} "
  f"(%{tr(iyilesme_q, 1)} iyileşme), RBF çekirdeğinde {tr(tm.loc[('8', 'rbf'), 'mae'])} (%{tr(iyilesme_r, 1)} iyileşme) değerine "
  f"düşmüştür. Kuantum çekirdeğin tabana göre iyileşmesi 10 katın tamamında gözlenmiş ve anlamlı bulunmuştur (Wilcoxon p {pt(p_reg_taban)}). "
  f"Kuantum ve RBF çekirdekleri arasındaki fark ise anlamlı değildir (p {pt(p_reg_qr)}). Sıralama başarımı sınıfa göre değişmiştir "
  f"(Şekil 8b): inclusion ve scratches sınıflarında Spearman ρ 0,45–0,64 aralığına ulaşırken, hatanın görüntünün büyük bölümüne "
  f"yayıldığı crazing ve patches sınıflarında 0,30 civarında kalmıştır.")
sekil("s07_regresyon.png", "Sınıf içi SVR sonuçları (D1, PCA-8): (a) sınıf ortalaması tabanına göre MAE iyileşmesi, (b) n = 100 için "
      "sınıf bazında gerçek ve tahmin edilen alan oranları arasındaki Spearman korelasyonu.")

baslik("4.5. Kuantum Çekirdeğin Davranışı", 2)
p(f"İç çapraz doğrulama büyük çoğunlukla küçük bant genişliklerini seçmiştir; 8 kubitte seçilen değerler 0,005–0,025 aralığında "
  f"yoğunlaşmıştır (Şekil 9b). Bu rejimde ZZ haritası girdinin düşük dereceli bir açılımına yaklaşmakta ve çekirdek RBF çekirdeğine "
  f"benzemektedir {a('florez')}. Sınıf başına 100 eğitim görüntüsünde kuantum ve RBF çekirdek matrisleri arasındaki CKA değeri 4 kubitte "
  f"{tr(cka.loc[('4', 100)], 2)}, 8 kubitte {tr(cka.loc[('8', 100)], 2)} olarak ölçülmüştür (Şekil 9a). İki çekirdek özdeş olmamakla "
  f"birlikte ürettikleri karar sınırları ve başarımlar pratikte birbirine çok yakındır. Büyük bant genişliklerinde ise kuantum çekirdek "
  f"matrisi birim matrise yaklaşmakta, her örnek yalnızca kendisine benzer hale gelmekte ve model ezberlemektedir {a('thanasilp')}. "
  f"Hesaplama maliyeti açısından, bant genişliği araması dahil bir kuantum modelin simülasyonla eğitimi D1'de 8 kubitte ortalama "
  f"{tr(sure['8|kuantum'], 1)} s, RBF modelinin eğitimi ise {tr(sure['8|rbf'], 2)} s sürmüştür (Şekil 9c).")
sekil("s08_cka_bw_sure.png", "Kuantum çekirdeğin davranışı (D1, temiz test): (a) kuantum ve RBF çekirdek matrisleri arasındaki CKA, "
      "(b) iç çapraz doğrulamanın seçtiği bant genişliği b değerlerinin dağılımı, (c) PCA-8 girdisinde hiperparametre araması dahil eğitim süresi.")

baslik("4.6. Kuantum Çekirdek Varyantları (D3)", 2)
p(f"Kuantum çekirdeğin geride kalmasının devre seçiminden kaynaklanıp kaynaklanmadığını sınamak için D2 ile aynı katlar üzerinde beş "
  f"varyant değerlendirilmiştir: iki katmanlı temel ZZ haritası (8 kubit), tek katmanlı ZZ haritası, dolanıklık içermeyen Z haritası, "
  f"projeksiyonlu kuantum çekirdek (PQK) {a('huang')} ve 12 kubitlik ZZ haritası. Her varyantın bant genişliği ayrı ayrı ayarlanmış ve "
  f"her biri aynı boyuttaki RBF çekirdeğiyle eşleştirilerek karşılaştırılmıştır (Tablo 8, Şekil 10).")
VS = [("ZZ-r2-8q", "Kuantum ZZ, 2 katman", 8), ("ZZ-r1-8q", "Kuantum ZZ, 1 katman", 8), ("Z-8q", "Kuantum Z, dolanıksız", 8),
      ("PQK-8q", "Kuantum PQK", 8), ("ZZ-r2-12q", "Kuantum ZZ, 2 katman", 12),
      ("RBF-8", "RBF", 8), ("RBF-12", "RBF", 12), ("Polinom-8", "Polinom", 8),
      ("Dogrusal-8", "Doğrusal", 8), ("RBF-tam", "RBF, tam öznitelik", 334)]
satir = []
for m, ad, q in VS:
    ref = "RBF-12" if q == 12 else ("RBF-8" if q == 8 else None)
    if ref and m != ref:
        dlt, pv, _ = wpair(m, ref); karsi = f"{tr(dlt)} ({'< 0,001' if pv < .001 else tr(pv, 3)})"
    else:
        karsi = "–"
    satir.append([ad, q, f"{tr(V(m))} ± {tr(vf.loc[(m, 'temiz'), 'std'])}", tr(V(m, "gurultu5")), tr(V(m, "bulanik0.5")),
                  karsi, tr(isure[m], 1)])
tablo("D3 deneyinde kuantum çekirdek varyantları ve klasik modellerin makro-F1 değerleri (tam veri, 10 kat)",
      satir, ["Model", "Boyut", "Temiz", "G, σ = 5", "B, σ = 0,5", "RBF'e göre fark (p)", "Süre (s)"], sola=(0,),
      vurgu=[4], genislik=[4.0, 1.4, 2.6, 1.8, 1.9, 3.0, 1.5],
      not_="Not: \"RBF'e göre fark\" sütunu aynı boyuttaki RBF çekirdeğine göre ortalama makro-F1 farkını ve parantez içinde "
           "Wilcoxon p değerini vermektedir. Boyut, kuantum modellerde kubit sayısına karşılık gelmektedir.")
p(f"Sekiz kubitte hiçbir varyant RBF çekirdeğine ulaşamamıştır: temel ZZ haritası {tr(d8)} (p {pt(p8)}), PQK {tr(dpqk)} (p {pt(ppqk)}) "
  f"farkla geride kalmıştır. Dolanıklık içermeyen Z haritası temel ZZ haritasıyla aynı başarımı göstermiştir (fark {tr(dz)}, p {pt(pz)}). "
  f"Bu sonuç, dolanıklığın bu görevde belirgin bir katkı sağlamadığını göstermekte ve Bowles ve arkadaşlarının {a('bowles')} gözlemiyle "
  f"örtüşmektedir. Kubit sayısının 12'ye çıkarılması kuantum çekirdeğin makro-F1 değerini {tr(dqq)} artırarak {tr(V('ZZ-r2-12q'))} "
  f"değerine taşımış (p {pt(pqq)}), aynı 12 boyutlu girdideki RBF çekirdeği ({tr(V('RBF-12'))}) ile farkı istatistiksel olarak anlamsız "
  f"hale getirmiştir ({tr(d12)}, p {pt(p12)}). Buna karşın 12 kubitlik modelin eğitimi {tr(isure['ZZ-r2-12q'], 0)} s, RBF çekirdeğininki "
  f"{tr(isure['RBF-12'], 1)} s sürmüş ve 12 boyutlu modeller bozulmalara 8 boyutlu modellerden daha duyarlı olmuştur.")
sekil("s09_tam_veri_modeller.png", "D3 deneyinde tüm modellerin makro-F1 değerleri, ortalama ve %95 güven aralığı: (a) temiz test, "
      "(b) Gauss gürültüsü, σ = 5. Daireler kuantum çekirdekleri, kareler RBF, üçgen polinom ve eşkenar dörtgen doğrusal çekirdeği göstermektedir.")

baslik("4.7. Kubit Sayısının Etkisi (D4)", 2)
d8k, p8k = ktw(8); d14k, p14k = ktw(14); d16k, p16k = ktw(16); d12g, p12g = ktw(12, "gurultu5")
anl = [q for q in KQ if ktw(q)[1] < 0.05]
p(f"Kuantum ve klasik çekirdeklerin tam öznitelikli RBF çekirdeğinin ({tr(V('RBF-tam'))}) gerisinde kalmasının PCA sıkıştırmasından "
  f"kaynaklanıp kaynaklanmadığı D4 deneyiyle incelenmiştir (Tablo {sayac['tablo'] + 1}, Şekil {sayac['sekil'] + 1}). Kubit sayısı 4'ten 16'ya "
  f"çıkarıldığında her iki çekirdeğin temiz test başarımı birlikte yükselmiş; ZZ çekirdeği {tr(kts(4, 'ZZ').mean())} değerinden "
  f"{tr(kts(16, 'ZZ').mean())} değerine, RBF çekirdeği {tr(kts(4, 'RBF').mean())} değerinden {tr(kts(16, 'RBF').mean())} değerine "
  f"ulaşmıştır. Yedi kubit sayısının yalnızca {'birinde' if len(anl) == 1 else str(len(anl)) + 'inde'} ({', '.join(map(str, anl))} kubit) "
  f"iki çekirdek arasındaki fark anlamlı bulunmuştur (8 kubitte {tr(d8k)}, p {pt(p8k)}). 14 ve 16 kubitte iki çekirdek aynı ortalama "
  f"başarımı göstermiştir (fark sırasıyla {tr(d14k, 4)} ve {tr(d16k, 4)}; p {pt(p14k)} ve p {pt(p16k)}). Bu sonuç, D2'de gözlenen küçük "
  f"farkın kuantum çekirdeğe özgü bir yetersizlikten çok sıkıştırılmış girdiden kaynaklandığını ve kubit sayısı arttıkça kuantum "
  f"çekirdeğin RBF çekirdeğiyle eşdeğer hale geldiğini göstermektedir. Buna karşın 16 kubitte bile iki çekirdek tam öznitelikli RBF "
  f"çekirdeğinin yaklaşık {tr(100 * (V('RBF-tam') - kts(16, 'ZZ').mean()), 1)} puan gerisinde kalmıştır. Gürültülü testte (σ = 5) kuantum "
  f"çekirdek hiçbir kubit sayısında RBF çekirdeğini geçmemiş, 12 kubitte anlamlı biçimde geride kalmıştır ({tr(d12g)}, p {pt(p12g)}). "
  f"Kuantum çekirdeğin hesaplama süresi ise kubit sayısıyla üstel olarak artmış ve 16 kubitte kat başına {tr(ksure[('ZZ', 16)], 0)} s'ye "
  f"ulaşmıştır; RBF çekirdeğinin süresi tüm boyutlarda {tr(ksure['RBF'].max(), 1)} s'nin altında kalmıştır. 16 kubitlik 10 katın "
  f"hesaplanması tek başına yaklaşık {tr(ktop[16] / 60, 1)} saat, D4 deneyinin tamamı ise 20 çekirdekli bir dizüstü bilgisayarda yaklaşık "
  f"4,4 saat sürmüştür.")
d16l, p16l = klw(16); d16s, p16s = klw(16, "ZZ"); d8l, p8l = klw(8); d16lg, p16lg = klw(16, "RBF", "gurultu5")
p(f"Donanıma uygun ZZ haritası (yalnız komşu kubit etkileşimi) aynı katlarda değerlendirildiğinde tüm kubit sayılarında RBF "
  f"çekirdeğinin yaklaşık bir puan gerisinde kalmıştır (8 kubitte {tr(d8l)}, p {pt(p8l)}; 16 kubitte {tr(d16l)}, p {pt(p16l)}). 16 kubitte "
  f"makro-F1 değeri {tr(kls(16).mean())} olmuş ve tam etkileşimli haritanın ({tr(kts(16, 'ZZ').mean())}) anlamlı biçimde gerisinde "
  f"kalmıştır ({tr(d16s)}, p {pt(p16s)}). Gürültülü testte (σ = 5) bu fark büyümüş ve RBF çekirdeğine göre {tr(d16lg)} değerine ulaşmıştır "
  f"(p {pt(p16lg)}). Buna karşılık donanıma uygun harita daha hızlı hesaplanmış, 16 kubitte kat başına süre {tr(lsure[16], 0)} s olmuştur. "
  f"Bu sonuç, D5'te gözlenen gürültü dayanıklılığının yaklaşık bir puanlık temiz test başarımı karşılığında elde edildiğini göstermektedir.")
sat = []
for q in KQ:
    dd, pp = ktw(q); dg, pg = ktw(q, "gurultu5")
    sat.append([q, f"{tr(kts(q, 'RBF').mean())} ± {tr(kts(q, 'RBF').std(ddof=1))}", f"{tr(kts(q, 'ZZ').mean())} ± {tr(kts(q, 'ZZ').std(ddof=1))}",
                f"{tr(dd, 4)} ({'< 0,001' if pp < .001 else tr(pp, 3)})", f"{tr(dg, 4)} ({'< 0,001' if pg < .001 else tr(pg, 3)})",
                f"{tr(kls(q).mean())} ± {tr(kls(q).std(ddof=1))}", tr(ksure[("ZZ", q)], 0), tr(ktop[q], 0)])
tablo("D4 deneyinde kubit sayısına göre RBF ve kuantum ZZ çekirdeklerinin makro-F1 değerleri (tam veri, 10 kat)",
      sat, ["Kubit", "RBF (temiz)", "Kuantum ZZ (temiz)", "Fark, temiz (p)", "Fark, G σ = 5 (p)", "Donanıma uygun ZZ (temiz)", "ZZ kat süresi (s)", "ZZ toplam (dk)"],
      genislik=[1.1, 2.3, 2.4, 2.4, 2.5, 2.4, 1.6, 1.6],
      not_="Not: Fark, kuantum ZZ çekirdeğinin aynı boyuttaki RBF çekirdeğine göre ortalama makro-F1 farkıdır; parantez içinde Wilcoxon "
           "p değeri verilmiştir. Donanıma uygun ZZ yalnız komşu kubitleri etkileştiren haritadır. Kat süresi, bant genişliği ve C ayarı dahil kat başına ortalama eğitim süresi; toplam, 10 katın toplam "
           "hesaplama süresidir.")
sekil("s12_kubit_taramasi.png", "Kubit sayısının etkisi (D4, tam veri, 10 kat): (a) temiz testte makro-F1, ortalama ve %95 güven aralığı; "
      "gri çizgi PCA uygulanmamış RBF referansıdır. (b) Bant genişliği ve C ayarı dahil kat başına eğitim süresi (logaritmik eksen). "
      "Daireler tam etkileşimli kuantum ZZ, üçgenler donanıma uygun ZZ, kareler RBF çekirdeğini göstermektedir. 4–12 kubitte beş kat eşzamanlı, 14–16 kubitte bellek nedeniyle katlar "
      "sırayla çalıştırıldığından süreler yaklaşık karşılaştırma amaçlıdır.")

baslik("4.8. Donanım Gürültüsünün Etkisi (D5)", 2)
p(f"D5 deneyinde kuantum çekirdeğin gerçek bir kuantum işlemcide nasıl davranacağı IBM Kingston gürültü modeliyle incelenmiştir "
  f"(Tablo {sayac['tablo'] + 1}). Çalışmanın temel ZZ haritası, cihazın doğrusal bağlı kubitlerine yerleştirildiğinde "
  f"{int(M('full', 'cz'))} iki kubitlik kapı gerektirmiştir. Bu devrede cihaz gürültüsü, ideal çekirdekte {tr(M('full', 'K_ideal_ort'))} "
  f"olan ortalama çekirdek değerini {tr(M('full', 'K_gurultu_ort'))} değerine düşürmüş, makro-F1 değerini ise {tr(M('full', 'f1_ideal'))} "
  f"değerinden {tr(M('full', 'f1_gurultu'))} değerine indirmiştir (p {pt(dnp('full', 'f1_ideal', 'f1_gurultu'))}). Yalnız komşu kubitleri "
  f"etkileştiren donanıma uygun harita {int(M('linear', 'cz'))} iki kubitlik kapıyla, temel haritanın yaklaşık onda biri uzunluğunda bir devreyle "
  f"gerçeklenmiştir. Bu devrede gürültülü çekirdek idealden ortalama {tr(M('linear', 'K_mae'))} sapmış (temel haritada "
  f"{tr(M('full', 'K_mae'))}), makro-F1 ise {tr(M('linear', 'f1_ideal'))} değerinden {tr(M('linear', 'f1_gurultu'))} değerine "
  f"gerilemiştir (p {pt(dnp('linear', 'f1_ideal', 'f1_gurultu'))}). Donanıma uygun haritada cihaz gürültüsü, yalnız 4.000 ölçümlük "
  f"örnekleme hatasının yol açtığı kayba ({tr(M('linear', 'f1_shots'))}) ek bir kayıp getirmemiştir; dolayısıyla bu devrede başarımı "
  f"sınırlayan temel etken donanım hatası değil, sonlu ölçüm sayısıdır. Ölçüm hatası, bant genişliği küçük seçildiğinde birbirine "
  f"yakın kalan çekirdek değerleri arasındaki farkları örttüğü için iki haritada da belirgin bir kayba yol açmıştır. Aynı alt kümede RBF "
  f"çekirdeği {tr(M('full', 'f1_rbf'))} makro-F1 ile her iki gürültülü kuantum çekirdekten anlamlı biçimde daha başarılı olmuştur "
  f"(p {pt(dnp('linear', 'f1_gurultu', 'f1_rbf'))}). Gürültü modelli simülasyon, {f'{int(dn.devre.sum()):,}'.replace(',', '.')} devre için yaklaşık "
  f"{tr(dn.sure_s.sum() / 3600, 1)} saat sürmüştür.")
etk = {"full": "Temel ZZ (tam etkileşim)", "linear": "Donanıma uygun ZZ (komşu)"}
sat = [[etk[h], int(M(h, "cz")), *[f"{tr(M(h, c))} ± {tr(S(h, c))}" for c in ["f1_ideal", "f1_shots", "f1_gurultu"]],
        tr(M(h, "K_mae")), tr(M(h, "K_kor"))] for h in ["full", "linear"]]
sat.append(["RBF (klasik referans)", "–", f"{tr(M('full', 'f1_rbf'))} ± {tr(S('full', 'f1_rbf'))}", "–", "–", "–", "–"])
tablo("D5 deneyinde IBM Kingston gürültü modeli altında 8 kubitlik kuantum çekirdeklerin makro-F1 değerleri (240 görüntü, 10 tekrar)",
      sat, ["Model", "İki kubitlik kapı", "İdeal", "Ölçüm (4.000)", "Cihaz gürültüsü", "Çekirdek MAE", "Korelasyon"], sola=(0,),
      genislik=[3.9, 1.7, 2.2, 2.2, 2.2, 1.8, 1.8],
      not_="Not: “Ölçüm” yalnız sonlu ölçüm sayısından kaynaklanan örnekleme hatasını, “Cihaz gürültüsü” kapı, eşevrelilik ve okuma "
           "hatalarını içeren IBM Kingston gürültü modelini (4.000 ölçüm) göstermektedir. Çekirdek MAE ve korelasyon, gürültülü ve ideal "
           "eğitim çekirdeği değerleri arasında hesaplanmıştır.")

baslik("4.9. Hipotez Testlerinin Özeti", 2)
p(f"Araştırma sorularına ilişkin hipotezler ve test sonuçları Tablo {sayac['tablo'] + 1}'de toplu olarak verilmiştir.")
tablo("Araştırma sorularına ilişkin hipotezler ve istatistiksel test sonuçları",
      [["AS1", "Kısıtlı veride kuantum > RBF", f"D1: 216 Wilcoxon testinde Holm sonrası 0 anlamlı; McNemar'da {n_rbf_iyi} koşulda RBF, {n_q_iyi} koşulda kuantum üstün", "Desteklenmedi"],
       ["AS1", "Kuantum > doğrusal", f"D2: 10 katın {int((w8.kuantum > w8.dogrusal).sum())}'unda kuantum üstün, p {pt(p_qd)}", "Desteklendi"],
       ["AS1", "Tam veride kuantum ≥ RBF (8 kubit)", f"D2: fark {tr((w8.kuantum - w8.rbf).mean())}, Wilcoxon p {pt(p_qr)}, McNemar p {pt(p_mc8)}", "Desteklenmedi"],
       ["AS2", "Kuantum bozulmaya daha dayanıklı", f"D1: {len(dw)} karşılaştırmanın Holm sonrası {oz['dusus_holm_anlamli']}'ı anlamlı", "Desteklenmedi"],
       ["AS3", "Kuantum SVR > sınıf ortalaması", f"D2: 10/10 kat, p {pt(p_reg_taban)}", "Desteklendi"],
       ["AS3", "Kuantum SVR > RBF SVR", f"D2: p {pt(p_reg_qr)}", "Desteklenmedi (fark yok)"],
       ["AS4", "İyileştirilmiş kuantum ≥ RBF", f"D3: 12 kubitte fark {tr(d12)}, p {pt(p12)}; 8 kubitte tüm varyantlar geride", "Kısmen (eşdeğer)"],
       ["AS4", "Kubit artışıyla kuantum ≥ RBF", f"D4: 14 ve 16 kubitte fark {tr(d14k, 4)} ve {tr(d16k, 4)} (p {pt(p14k)}, {pt(p16k)})", "Kısmen (eşdeğer)"],
       ["AS4", "Kuantum çekirdek donanım gürültüsüne dayanıklı", f"D5: temel haritada makro-F1 {tr(M('full', 'f1_ideal'))} değerinden {tr(M('full', 'f1_gurultu'))} değerine düştü (p {pt(dnp('full', 'f1_ideal', 'f1_gurultu'))})", "Desteklenmedi"]],
      ["Soru", "Hipotez", "Kanıt", "Karar"], genislik=[1.3, 4.3, 7.4, 2.8], sola=(1, 2))

# ================= 5. TARTIŞMA =================
baslik("5. Tartışma", 1)
baslik("5.1. Klasik Çekirdeklerin Güvenilirliği", 2)
p(f"HOG ve LBP özniteliklerine dayanan klasik SVM, çelik yüzey hatası türünü tam veride {tr(V('RBF-tam'))} makro-F1 ile tanımış, sınıf "
  f"başına yalnızca 10 eğitim örneğiyle bile {tr(F('tam', 10, 'rbf'))} değerine ulaşmıştır. Sınıf içi SVR, hata alanını sınıf "
  f"ortalamasına göre anlamlı biçimde daha iyi kestirmiştir. Veri sızıntısını önleyen iç doğrulama, eşleştirilmiş testler, çoklu "
  f"karşılaştırma düzeltmesi ve iki bağımsız deney tasarımında tutarlı sonuçlar, bulguların rastlantısal olmadığını desteklemektedir.")
baslik("5.2. Kuantum Çekirdeğin Klasik Çekirdeklere Göre Konumu", 2)
p(f"Kuantum çekirdeğin RBF çekirdeğini geçememesi dört etkenle açıklanabilir. Birincisi, genellemenin mümkün olduğu küçük bant "
  f"genişliklerinde kuantum çekirdek RBF çekirdeğine yakınsamaktadır {a('florez')}; bu çalışmada ölçülen yüksek CKA değerleri ve "
  f"benzer karışıklık örüntüleri bu açıklamayı doğrudan desteklemektedir. İkincisi, kuantum avantajı verinin klasik çekirdeklerce "
  f"öğrenilmesi zor bir yapı taşımasını gerektirmektedir {a('huang')}; HOG ve LBP gibi klasik öznitelikler böyle bir yapı taşımamaktadır. "
  f"Üçüncüsü, 334 boyutlu öznitelik bilgisinin 8 veya 12 boyuta sıkıştırılması tüm çekirdekleri PCA uygulanmamış RBF çekirdeğinin "
  f"{tr(100 * (V('RBF-tam') - V('RBF-12')), 1)}–{tr(100 * (V('RBF-tam') - V('RBF-8')), 1)} puan gerisine itmekte ve kuantum devresinin "
  f"işleyebileceği bilgiyi sınırlamaktadır. Dördüncüsü, gürültüsüz simülasyonda dahi kuantum modellerin eğitimi aynı boyuttaki RBF "
  f"modellerine göre yaklaşık 4 ile 80 kat arasında daha uzun sürmüştür. D5'in gösterdiği gibi gerçek donanımda sonlu ölçüm sayısı "
  f"ve kapı hataları bu açığı büyütmekte, uzun devreli temel haritada başarımı belirgin biçimde düşürmektedir {a('thanasilp')}.")
p(f"D4 ve D5 birlikte değerlendirildiğinde iki yönlü bir sonuç ortaya çıkmaktadır. Bir yandan kubit sayısı arttıkça kuantum çekirdek "
  f"RBF çekirdeğiyle eşdeğer başarıma ulaşmakta, diğer yandan daha fazla kubit ve tam etkileşimli devre gerçek donanımda daha uzun, "
  f"dolayısıyla gürültüye daha açık devreler anlamına gelmektedir. Donanıma uygun, kısa devreli haritaların gürültüye belirgin biçimde "
  f"daha dayanıklı olması, ancak tam veride temiz test başarımında yaklaşık bir puan kaybetmesi, gerçek donanım için devre seçiminin "
  f"başarım ile gürültü dayanıklılığı arasında bir ödünleşim olduğunu göstermektedir.")
p(f"Bu bulgular, kuantum çekirdeklerin genel olarak işlevsiz olduğu biçiminde yorumlanmamalıdır. Sonuçlar, bu veri ve öznitelik "
  f"temsiliyle standart kuantum çekirdeklerin RBF çekirdeğini geçemediğini göstermektedir. D3'te kubit sayısı arttıkça RBF ile aradaki "
  f"farkın kapanması, devre tasarımı ve girdi temsili üzerinde çalışılarak iyileştirme yapılabileceğine işaret etmektedir. Literatürde "
  f"bu yönde öne çıkan yaklaşımlar şunlardır. Devre parametrelerinin çekirdek-hedef hizalamasıyla veriden öğrenildiği eğitilebilir "
  f"kuantum çekirdekler, sabit ZZ haritasına göre veriye daha uyumlu çekirdekler üretebilir {a('hubregtsen')}. Veride bir simetri ya da "
  f"grup yapısı bulunduğunda bu yapıyı kodlayan kovaryant kuantum çekirdekler klasik yöntemlerden ayrışabilir {a('glick')}; çelik "
  f"dokusundaki öteleme ve dönme değişmezliği bu açıdan değerlendirilebilecek bir adaydır. Evrişimli sinir ağı gömmeleri gibi daha "
  f"bilgi yoğun ve bozulmaya dayanıklı girdiler hem kubit darboğazını hem de dayanıklılık sorununu hafifletebilir. Son olarak daha fazla "
  f"ve daha düşük gürültülü kubit PCA sıkıştırmasını azaltmaya olanak tanıyacaktır; ancak çekirdek yoğunlaşması {a('thanasilp')} "
  f"nedeniyle kubit artışı tek başına yeterli olmayacak, bant genişliği ayarı her durumda gerekli olacaktır.")
baslik("5.3. Önceki Kıyaslama Çalışmalarıyla İlişki", 2)
p(f"Schnabel ve Roth {a('schnabel')} ile Bowles ve arkadaşlarının {a('bowles')} geniş kıyaslama çalışmaları, bant genişliği "
  f"ayarlanmış kuantum çekirdeklerin klasik çekirdekleri genel olarak geçmediğini göstermiştir. Bu bulgu, mevcut çalışmanın gerekliliğini "
  f"ortadan kaldırmamaktadır. İlk olarak, söz konusu çalışmalar tablo ve sentetik veriler üzerinde yürütülmüş, gerçek bir endüstriyel "
  f"görüntü görevini kapsamamıştır. İkinci olarak, kuantum çekirdekler için en sık öne sürülen avantaj olan kısıtlı veri ve bozulmuş "
  f"girdi koşulları, sınıf başına 10 örneğe kadar inen eğitim kümeleri ve kontrollü bozulma düzeyleriyle bu çalışmalarda "
  f"sınanmamıştır. Üçüncü olarak, görüntüden türetilen sürekli bir hedefte kuantum çekirdekli SVR ile kubit ölçeklemesi ve donanım "
  f"gürültüsünün aynı veri üzerinde birlikte incelenmesi literatürde yer almamaktadır. Uygulama alanına özgü kuantum avantajı "
  f"iddialarının {a('beaulieu')} ancak o alanda güçlü klasik taban çizgileriyle yapılan deneylerle doğrulanabileceği düşünüldüğünde, "
  f"bu çalışmanın sonuçlarının genel kıyaslamalarla uyumlu çıkması bir tekrar değil, bu bulguların çelik yüzey denetimi gibi endüstriyel "
  f"bir görüntü görevine genellenebildiğinin bağımsız bir doğrulamasıdır.")
baslik("5.4. Sınırlılıklar", 2)
p("Çalışmanın bazı sınırlılıkları bulunmaktadır. D1–D4'teki kuantum çekirdekler gürültüsüz durum vektörü simülasyonuyla "
  "hesaplanmıştır. Donanım gürültüsü D5'te yalnız 8 kubitte ve 240 görüntülük alt kümelerde, gerçek cihaz yerine onun kalibrasyon "
  "verisinden kurulan gürültü modeliyle incelenmiştir; gerçek cihazdaki zamana bağlı sapmalar bu modelde yer almamaktadır. Regresyon "
  "hedefi piksel maskesi yerine sınırlayıcı kutulardan türetildiği için hata alanının vekil bir ölçüsüdür. Yalnızca bir öznitelik ailesi (HOG ve LBP) kullanıldığından sonuçlar farklı "
  "öznitelik temsillerine doğrudan genellenemeyebilir. D1'deki 10 tekrar ve geniş Holm ailesi, küçük farkları saptama gücünü "
  "sınırlamaktadır; ancak ölçülen farkların zaten küçük olması ana sonucu değiştirmemektedir. Veri, NEU-DET'in kamuya açık bir GitHub "
  "kopyasından alınmış olup resmi IEEE DataPort sürümüyle dosya düzeyinde karşılaştırılmamıştır.")

# ================= 6. SONUÇ =================
baslik("6. Sonuç", 1)
p(f"Bu çalışmada NEU-DET çelik yüzey hatası veri setinde kuantum ve klasik çekirdekli SVM ile SVR, kısıtlı veri ve görüntü bozulması "
  f"koşullarında beş deneyle karşılaştırılmıştır. Klasik SVM'ler güvenilir sonuçlar vermiş ve {tr(V('RBF-tam'))} makro-F1 değerine "
  f"ulaşmıştır. Kuantum ZZ çekirdeği doğrusal ve polinom çekirdeklerden daha iyi, 8 kubitte aynı boyuttaki RBF çekirdeğinden ise küçük "
  f"fakat anlamlı biçimde daha düşük başarım göstermiş; kısıtlı veri ve bozulma koşullarında üstünlük sağlamamıştır. Kubit sayısı "
  f"arttıkça bu fark kapanmış, 14 ve 16 kubitte iki çekirdek aynı başarıma ({tr(kts(16, 'ZZ').mean())}) ulaşmış, ancak kuantum çekirdek "
  f"hiçbir koşulda RBF çekirdeğini geçmemiştir. IBM Kingston gürültü modeliyle yapılan simülasyonda tam etkileşimli devrenin başarımı "
  f"{tr(M('full', 'f1_ideal'))} değerinden {tr(M('full', 'f1_gurultu'))} değerine düşmüş; on kat kısa donanıma uygun devre gürültüye "
  f"çok daha dayanıklı olmuş, ancak tam veride yaklaşık bir puan daha düşük başarım göstermiştir.")
p("Bulgular dört soru etrafında değerlendirilebilir. Birincisi, çalışmanın literatüre katkısı, kuantum çekirdek avantajı iddiasının ilk "
  "kez gerçek bir endüstriyel görüntü görevinde, kısıtlı veri ve kontrollü bozulma altında, regresyon görevi dahil ve istatistiksel "
  "testlerle sınanmasıdır; sonuçların geniş kıyaslama çalışmalarıyla uyumlu çıkması bu bulgunun endüstriyel görüntü verisine "
  "genellenebildiğini doğrulamaktadır. İkincisi, PCA ile boyut indirgeme kuantum çekirdeği RBF çekirdeğine göre dezavantajlı "
  "kılmamaktadır; her iki çekirdek aynı girdiyi kullanmakta ve aradaki fark kubit sayısı arttıkça kaybolmaktadır. İki çekirdeğin "
  "tam öznitelikli RBF çekirdeğinin gerisinde kalması ise sıkıştırmanın ortak bedelidir. Üçüncüsü, gerçek donanımda kuantum "
  "çekirdeğin başarımı devre uzunluğuna bağlıdır; kısa ve donanıma uygun devreler gürültüye dayanıklıdır, ancak bu dayanıklılık bir "
  "miktar başarım kaybıyla elde edilmektedir. Dördüncüsü, sonucun mekanizması olan bant genişliği ayarlanmış kuantum çekirdeğin RBF "
  "çekirdeğine yakınsaması, veri setine özgü değildir; bu nedenle klasik özniteliklerle temsil edilen başka çelik yüzey veri "
  "setlerinde de benzer bir sonuç beklenmektedir. Bu beklentinin ikinci bir veri setiyle doğrulanması çalışmanın doğal devamıdır.")
p("Sonuç olarak standart kuantum çekirdekler klasik görüntü öznitelikleri üzerinde kendiliğinden avantaj sağlamamaktadır; olası bir "
  "avantajın eğitilebilir veya veriye özgü kuantum gömmeleriyle aranması gerekmektedir. Gelecek çalışmalarda eğitilebilir ve "
  "kovaryant kuantum çekirdeklerin, bozulmalı veriyle eğitimin ve donanıma uygun devrelerin ikinci bir çelik yüzey veri setinde ve "
  "gerçek kuantum donanımında sınanması planlanmaktadır.")

# ================= KAYNAKLAR =================
baslik("Kaynaklar", 1)
for i, k in enumerate(SIRA, 1):
    par = d.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    par.paragraph_format.left_indent = Cm(0.9); par.paragraph_format.first_line_indent = Cm(-0.9)
    par.paragraph_format.line_spacing = 1.15; par.paragraph_format.space_after = Pt(4)
    rn = par.add_run(f"[{i}]\t{KAYNAK[k]}"); rn.font.size = Pt(10)
    par.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
kullanilmayan = set(KAYNAK) - set(SIRA)
assert not kullanilmayan, kullanilmayan

cikti = KOK / "rapor" / "On_Degerlendirme_Raporu.docx"
d.save(cikti); print(cikti, "kaynak:", len(SIRA))
