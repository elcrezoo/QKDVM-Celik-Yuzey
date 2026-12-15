"""NEU-DET veri setini okur, kutu etiketlerinden hata alan oranini hesaplar,
birebir kopya goruntuleri ayiklar ve data/neu_tablo.csv dosyasini yazar.

Regresyon hedefi r: goruntudeki tum hata kutularinin BIRLESIMININ alani / goruntu alani.
"""
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

KOK = Path(__file__).resolve().parents[1]
KAYNAK = KOK / "data" / "neu_det_src"
SINIFLAR = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def kutu_orani(xml_yolu: Path):
    kok = ET.parse(xml_yolu).getroot()
    W = int(kok.find("size/width").text); H = int(kok.find("size/height").text)
    maske = np.zeros((H, W), bool); n = 0
    for nesne in kok.iter("object"):
        b = nesne.find("bndbox")
        x0, y0, x1, y1 = (int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
        maske[max(y0 - 1, 0):y1, max(x0 - 1, 0):x1] = True; n += 1
    return maske.mean(), n


def tablo_olustur():
    satirlar = []
    for gdir, adir in [("IMAGES", "ANNOTATIONS"), ("Validation_Images", "Validation_Annotations")]:
        for img in sorted((KAYNAK / gdir).glob("*.jpg")):
            sinif = img.stem.rsplit("_", 1)[0]
            r, n = kutu_orani(KAYNAK / adir / (img.stem + ".xml"))
            piks = np.asarray(Image.open(img).convert("L"))
            satirlar.append(dict(dosya=str(img.relative_to(KOK)), ad=img.stem, sinif=sinif,
                                 y=SINIFLAR.index(sinif), alan=r, kutu=n,
                                 md5=hashlib.md5(piks.tobytes()).hexdigest()))
    df = pd.DataFrame(satirlar)
    kopya = df.duplicated("md5", keep="first")
    print(f"toplam {len(df)} goruntu, birebir kopya {kopya.sum()}: {df.loc[kopya, 'ad'].tolist()}")
    df = df[~kopya].reset_index(drop=True)
    df.to_csv(KOK / "data" / "neu_tablo.csv", index=False)
    print(df.groupby("sinif").agg(n=("ad", "size"), alan_ort=("alan", "mean"), alan_ss=("alan", "std")).round(3))
    return df


if __name__ == "__main__":
    tablo_olustur()
