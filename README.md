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
| `src/kubit_taramasi.py` | D4 kubit sayısı taraması: 4–16 kubit, RBF, ZZ ve donanıma uygun ZZ |
| `src/donanim_gurultusu.py` | D5 donanım gürültüsü: IBM Kingston (Heron r2) gürültü modelli simülasyon, 120 görüntülük alt küme |
| `src/tam_oznitelik.py` | Ek deney, SVM: doğrusal, polinom ve RBF çekirdekleri 334 özniteliğin tamamıyla (PCA yok; D1 ve D2 bölmeleri) |
| `src/tam_oznitelik_regresyon.py` | Ek deney, SVR: aynı üç çekirdek 334 öznitelikle (D1 ve D2 bölmeleri) |
| `src/sekiller.py` | Rapordaki 12 şekil |
| `src/analiz.py` | Tablolar, Wilcoxon / McNemar / Holm, şekiller |
| `src/rapor.py` | Ön değerlendirme raporunu (Word) `rapor/` klasörüne üretir; rapor depoda paylaşılmamıştır |
| `results/` | Ham sonuçlar (`siniflandirma.csv`, `regresyon.csv`), özet tablolar, `ozet.json` |
| `figures/` | Rapordaki şekiller |

## RBF ve RBF-334

| Model | Girdi | Kullanım amacı |
|---|---|---|
| RBF | PCA ile elde edilen 8 bileşen (kuantum çekirdekle aynı girdi) | Çekirdeklerin eşit koşulda karşılaştırılması |
| RBF-334 | HOG ve LBP özniteliklerinin tamamı (334), PCA yok | Boyut indirgemenin yol açtığı kaybı gösteren üst referans |

Kuantum ZZ çekirdeğinde her öznitelik bir kubite yazıldığından 334 öznitelik 334 kubit gerektirir ve simüle edilemez. Klasik çekirdeklerin üçü ayrıca 334 öznitelikle de eğitilmiştir (tam veri, 2×5 kat ortalaması):

| Çekirdek | Makro-F1, 8 bileşen | Makro-F1, 334 öznitelik | MAE, 334 öznitelik (SVR) |
|---|---|---|---|
| Doğrusal | 0,854 | 0,907 | 0,138 |
| Polinom | 0,870 | 0,904 | 0,108 |
| RBF | 0,881 | 0,948 | 0,095 |
| Kuantum ZZ | 0,873 | - | - |

Sınıf ortalaması tabanının MAE değeri 0,121'dir. RBF-334, `siniflandirma.csv`, `tam_siniflandirma.csv` ve `regresyon.csv` dosyalarında `boyut = tam`, `iyilestirme.csv` dosyasında `RBF-tam` adıyla kayıtlıdır.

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
| `src/kubit_taramasi.py` | `results/kubit_taramasi.csv`, `kubit_taramasi_zz2lin.csv` |
| `src/donanim_gurultusu.py` | `results/donanim_gurultusu.csv`, `donanim_cekirdek_ornek.npz` |
| `src/tam_oznitelik.py` | `results/tam_oznitelik.csv` |
| `src/tam_oznitelik_regresyon.py` | `results/tam_oznitelik_regresyon.csv` |
| `src/analiz.py` | `results/tablolar/`, `ozet.json` |
| `src/sekiller.py` | `figures/` |

## Yeniden üretmek

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python src\veri.py
.venv\Scripts\python src\ozellik.py
.venv\Scripts\python src\deney.py 10 16
.venv\Scripts\python src\tam_veri.py
.venv\Scripts\python src\kuantum_iyilestirme.py
.venv\Scripts\python src\kubit_taramasi.py 4,6,8,10,12,14,16 2
.venv\Scripts\python src\kubit_taramasi.py 4,6,8,10,12,14,16 2 zz2lin
.venv\Scripts\python src\donanim_gurultusu.py 5 10 16
.venv\Scripts\python src\tam_oznitelik.py
.venv\Scripts\python src\tam_oznitelik_regresyon.py
.venv\Scripts\python src\analiz.py
.venv\Scripts\python src\sekiller.py
```

`deney.py` ikinci argümanı paralel iş sayısıdır. 20 çekirdekli dizüstünde tam deney yaklaşık 15–20 dakika sürer. GPU ya da kuantum donanımı gerekmez; kuantum çekirdek Qiskit durum vektörü simülasyonuyla tam (gürültüsüz) hesaplanır.

## Veri kaynağı

NEU Surface Defect Database (Song & Yan, 2013; NEU-DET, He vd., 2020). Bu çalışmadaki kopya, GitHub'daki `siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection` deposundaki `IMAGES`, `ANNOTATIONS`, `Validation_*` klasörlerinden alınmıştır. Resmi kaynak IEEE DataPort'tur (DOI 10.21227/j84r-f770).
