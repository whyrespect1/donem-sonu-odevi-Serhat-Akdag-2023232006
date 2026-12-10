# -*- coding: utf-8 -*-
"""
SEHİM MODÜLÜ — Kiriş Orta Nokta Sehimi (mm) Tahmini Eğitim Betiği

Çalıştırma (depo klasöründen):   python modules/sehim/train.py
Üretmesi gereken dosyalar:        modules/sehim/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py sehim
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — Değiştirilebilir tüm ayarlar
# ============================================================================
PARAMETRELER = {
    "log_hedef_dene": True,  # Kuvvet yasası ilişkisi için log(sehim) dönüşümünü dene
    "ridge": {
        "alpha": 1.0,        # L2 düzenlileştirme katsayısı
    },
    "rastgele_orman": {
        "n_estimators": 300,     # Ağaç sayısı
        "max_depth": None,       # Maksimum derinlik
        "min_samples_leaf": 2,   # Yapraktaki en az örnek sayısı
        "max_features": 1.0,     # Bölünmede bakılacak özellik oranı
    },
    "gradient_boosting": {
        "n_estimators": 350,     # Ardışık ağaç sayısı
        "learning_rate": 0.05,   # Öğrenme hızı
        "max_depth": 3,          # Ağaç derinliği
        "subsample": 0.85,       # Alt örnekleme oranı
        "min_samples_leaf": 2,   # Yapraktaki en az örnek sayısı
    },
}

MODUL = "sehim"
X, y, gruplar = veri_yukle(MODUL)

# 1) Ön işleme: Kategorik sütunlar OneHotEncoder, sayısal sütunlar StandardScaler ile dönüştürülür
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday modeller (sehim açıklık ve kesit yüksekliğiyle doğrusal olmayan ilişkili olduğu için log hedef adayları dahildir)
adaylar = {
    "Ridge": Pipeline([
        ("on", on_isleme),
        ("model", Ridge(**PARAMETRELER["ridge"])),
    ]),
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42)),
    ]),
    "Gradient Boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ]),
}

if PARAMETRELER["log_hedef_dene"]:
    adaylar["Ridge + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme), ("model", Ridge(**PARAMETRELER["ridge"]))]),
        func=np.log,
        inverse_func=np.exp,
    )
    adaylar["Rastgele orman + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme), ("model", RandomForestRegressor(**PARAMETRELER["rastgele_orman"], random_state=42))]),
        func=np.log,
        inverse_func=np.exp,
    )
    adaylar["Gradient Boosting + log hedef"] = TransformedTargetRegressor(
        regressor=Pipeline([("on", on_isleme), ("model", GradientBoostingRegressor(**PARAMETRELER["gradient_boosting"], random_state=42))]),
        func=np.log,
        inverse_func=np.exp,
    )

print("--- Taban Model ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, aday_model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, aday_model, X, y, gruplar)

# 3) En yüksek R² skoruna sahip adayı seç, tüm veriyle eğit ve kaydet
secilen = max(sonuclar, key=lambda a: sonuclar[a]["r2"])
print(f"\nSeçilen model: {secilen} (CV R² = {sonuclar[secilen]['r2']:.4f})")
en_iyi_model = adaylar[secilen].fit(X, y)

if "Ridge" in secilen:
    model_ayarlari = PARAMETRELER["ridge"]
elif "Rastgele orman" in secilen:
    model_ayarlari = PARAMETRELER["rastgele_orman"]
else:
    model_ayarlari = PARAMETRELER["gradient_boosting"]

model_kaydet(
    MODUL,
    en_iyi_model,
    X,
    y,
    cv=sonuclar[secilen],
    taban=taban,
    algoritma=secilen,
    parametreler={
        "on_isleme": "OneHotEncoder + StandardScaler",
        "hedef_donusumu": "log" if "log" in secilen else "yok",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **model_ayarlari,
    },
    sinirlar=[
        "Sehim hesabı açıklığın dördüncü kuvveti ve kesit yüksekliğinin küpüyle doğrusal olmayan biçimde değiştiğinden, eğitim aralığı dışındaki çok uzun açıklık veya narin kesitlerde hata büyüyebilir.",
        "Model yalnızca basit mesnetli tipik malzeme ve kesit kabullerine göre üretilmiş 400 yapay örneği öğrenir; farklı mesnet koşulları, çatlamış kesit davranışı ve sünme etkileri tahmine dahil değildir.",
        "Eğitim verisinde bulunmayan yeni bir malzeme veya kesit tipi girildiğinde model ortalama kategorik etki üzerinden yaklaşık sonuç üretir.",
    ],
)