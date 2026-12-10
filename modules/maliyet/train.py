# -*- coding: utf-8 -*-
"""
MALİYET MODÜLÜ — İnşaat Maliyet Tahmini Eğitim Betiği

Çalıştırma (depo klasöründen):   python modules/maliyet/train.py
Üretmesi gereken dosyalar:        modules/maliyet/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py maliyet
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

PARAMETRELER = {
    "log_hedef_dene": True,  # Hedefin logaritmasını alan (TransformedTargetRegressor) adayları dene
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
        "n_estimators": 300,     # Ardışık ağaç sayısı
        "learning_rate": 0.05,   # Öğrenme hızı
        "max_depth": 3,          # Ağaç derinliği
        "subsample": 0.85,       # Her ağaçta kullanılan veri oranı
        "min_samples_leaf": 3,   # Yapraktaki en az örnek sayısı
    },
}

MODUL = "maliyet"
X, y, gruplar = veri_yukle(MODUL)

kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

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
        "Eğitim verisi yalnızca 400 yapay projeden oluşur; eğitim aralığının dışındaki aşırı büyük alanlarda veya çok yüksek kat sayılarında tahmin hatası artabilir.",
        "Model yalnızca inşaat alanı, kat sayısı, yapım yılı, zemin sınıfı ve şehir değişkenlerini görür; taşıyıcı sistem türü, cephe kalitesi ve güncel piyasa dalgalanmaları tahmine dahil değildir.",
        "Eğitim setinde bulunmayan yeni bir şehir veya farklı zemin sınıfı girildiğinde model ortalama etki üzerinden genelleme yapar ve sapma oluşabilir.",
    ],
)
