# Kuantum ve Klasik Çekirdekli SVM ile Çelik Yüzey Hatası Sınıflandırması ve Regresyonu

Kısıtlı veri ve görüntü bozulması altında deneysel bir değerlendirme (yüksek lisans projesi, Enes Bozkurt).

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `data/neu_det_src/` | NEU-DET görüntüleri (1.800 adet, 200×200 gri) ve Pascal VOC kutu etiketleri |
| `data/neu_tablo.csv` | Görüntü listesi, sınıf, hata alan oranı (regresyon hedefi); birebir kopya ayıklanmış (1.799) |
| `src/veri.py` | Etiketleri okur, alan oranını hesaplar, kopyaları ayıklar |
| `src/ozellik.py` | Bozulmalar (gürültü, bulanıklık) ve HOG+LBP öznitelikleri |
| `src/deney.py` | D1 kısıtlı veri deneyi: 4 çekirdek × SVM + sınıf içi SVR, 10 tekrar |
| `src/tam_veri.py` | D2 tam veri deneyi (1.799 görüntü, 2×5 katlı CV) |
| `src/kuantum_iyilestirme.py` | D3 kuantum varyantları (ZZ 1/2 katman, Z, PQK, 12 kubit) |
| `src/donanim_gurultusu.py` | D4 donanım gürültüsü: IBM Kingston (Heron r2) gürültü modelli simülasyon, 120 görüntülük alt küme |
| `src/sekiller.py` | Rapordaki 12 şekil |
| `src/analiz.py` | Tablolar, Wilcoxon / McNemar / Holm, şekiller |
| `src/rapor.py` | Ön değerlendirme raporunu (Word) `rapor/` klasörüne üretir; rapor depoda paylaşılmamıştır |
| `results/` | Ham sonuçlar (`siniflandirma.csv`, `regresyon.csv`), özet tablolar, `ozet.json` |
| `figures/` | Rapordaki şekiller |

## Çalışma ortamı

Python 3.12, scikit-learn 1.10, Qiskit 2.6, qiskit-machine-learning 0.9; gürültü deneyi için qiskit-aer 0.18 ve qiskit-ibm-runtime 0.52 (`requirements.txt`).

## Dosyalar ve ürettikleri çıktılar

| Dosya | Çıktı |
|---|---|
| `src/veri.py` | `data/neu_tablo.csv` |
| `src/ozellik.py` | `results/ozellikler.npz` |
| `src/deney.py` | `results/siniflandirma.csv`, `regresyon.csv` |
| `src/tam_veri.py` | `results/tam_siniflandirma.csv`, `tam_regresyon.csv` |
| `src/kuantum_iyilestirme.py` | `results/iyilestirme.csv`, `tahminler.csv` |
| `src/donanim_gurultusu.py` | `results/donanim_gurultusu.csv`, `donanim_cekirdek_ornek.npz` |
| `src/analiz.py` | `results/tablolar/`, `ozet.json` |
| `src/sekiller.py` | `figures/` |
| `src/rapor.py` | `rapor/On_Degerlendirme_Raporu.docx` |

## Yeniden üretmek

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python src\veri.py
.venv\Scripts\python src\ozellik.py
.venv\Scripts\python src\deney.py 10 16
.venv\Scripts\python src\tam_veri.py
.venv\Scripts\python src\kuantum_iyilestirme.py
.venv\Scripts\python src\donanim_gurultusu.py 5 10 16
.venv\Scripts\python src\analiz.py
.venv\Scripts\python src\sekiller.py
.venv\Scripts\python src\rapor.py
```

`deney.py` ikinci argümanı paralel iş sayısıdır. 20 çekirdekli dizüstünde tam deney yaklaşık 15–20 dakika sürer. GPU ya da kuantum donanımı gerekmez; kuantum çekirdek Qiskit durum vektörü simülasyonuyla tam (gürültüsüz) hesaplanır.

## Veri kaynağı

NEU Surface Defect Database (Song & Yan, 2013; NEU-DET, He vd., 2020). Bu çalışmadaki kopya, GitHub'daki `siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection` deposundaki `IMAGES`, `ANNOTATIONS`, `Validation_*` klasörlerinden alınmıştır. Resmi kaynak IEEE DataPort'tur (DOI 10.21227/j84r-f770).
