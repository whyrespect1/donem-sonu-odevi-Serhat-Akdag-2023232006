# -*- coding: utf-8 -*-
"""
ZEMİN MODÜLÜ — Kumlu Tabakada Sıvılaşma Riski Sınıflandırma Eğitim Betiği

Çalıştırma (depo klasöründen):   python modules/zemin/train.py
Üretmesi gereken dosyalar:        modules/zemin/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py zemin
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — Değiştirilebilir tüm ayarlar
# ============================================================================
PARAMETRELER = {
    "lojistik_regresyon": {
        "C": 1.0,                     # Ters düzenlileştirme katsayısı
        "class_weight": "balanced",   # Sıvılaşan sınıf duyarlılığını (recall) korumak için dengeli ağırlık
        "max_iter": 1000,             # Maksimum iterasyon
    },
    "rastgele_orman": {
        "n_estimators": 300,          # Ağaç sayısı
        "max_depth": 8,               # Aşırı öğrenmeyi önlemek için derinlik sınırı
        "min_samples_leaf": 2,        # Yapraktaki en az örnek sayısı
        "max_features": "sqrt",       # Bölünmede bakılacak özellik sayısı
        "class_weight": "balanced",   # Pozitif sınıf yakalama oranını artırmak için dengeli ağırlık
    },
    "gradient_boosting": {
        "n_estimators": 250,          # Ardışık ağaç sayısı
        "learning_rate": 0.05,        # Öğrenme hızı
        "max_depth": 3,               # Ağaç derinliği
        "subsample": 0.85,            # Alt örnekleme oranı
    },
}

MODUL = "zemin"
X, y, gruplar = veri_yukle(MODUL)

# 1) Ön işleme: Tüm girdiler sayısaldır; StandardScaler Pipeline içinde uygulanır
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday sınıflandırıcı modeller (cv_olc ve taban_olc, gruplar=sondaj_no ile otomatik GroupKFold(5) kullanır)
adaylar = {
    "Lojistik regresyon": Pipeline([
        ("on", on_isleme),
        ("model", LogisticRegression(**PARAMETRELER["lojistik_regresyon"], random_state=42)),
    ]),
    "Rastgele orman": Pipeline([
        ("on", on_isleme),
        ("model", RandomForestClassifier(**PARAMETRELER["rastgele_orman"], random_state=42)),
    ]),
    "Gradient Boosting": Pipeline([
        ("on", on_isleme),
        ("model", GradientBoostingClassifier(**PARAMETRELER["gradient_boosting"], random_state=42)),
    ]),
}

print("--- Taban Model ---")
taban = taban_olc(MODUL, X, y, gruplar)

sonuclar = {}
for ad, aday_model in adaylar.items():
    print(f"--- {ad} ---")
    sonuclar[ad] = cv_olc(MODUL, aday_model, X, y, gruplar)

# 3) Hem doğruluk (accuracy >= 0.80) hem de pozitif sınıf duyarlılığı (recall >= 0.65) dengesi en iyi adayı seç
secilen = max(sonuclar, key=lambda a: 0.5 * sonuclar[a]["accuracy"] + 0.5 * sonuclar[a]["recall_pozitif"])
print(f"\nSeçilen model: {secilen} (CV Accuracy = {sonuclar[secilen]['accuracy']:.4f}, Recall = {sonuclar[secilen]['recall_pozitif']:.4f})")
en_iyi_model = adaylar[secilen].fit(X, y)

if "Lojistik" in secilen:
    model_ayarlari = PARAMETRELER["lojistik_regresyon"]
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
        "on_isleme": "StandardScaler",
        "cv": "GroupKFold(5) [sondaj_no]",
        **model_ayarlari,
    },
    sinirlar=[
        "Eğitim verisi yaklaşık 300 yapay sondaj tabakası kaydından oluşur; eğitim aralığının dışındaki aşırı derinlik, çok düşük SPT N1_60 veya yüksek PGA değerlerinde tahmin hatası artabilir.",
        "Model yalnızca SPT ve temel gerilme parametrelerini dikkate alır; deprem büyüklüğü (Mw), kil içeriği (plastisite indeksi) ve ince tabaka geçiş etkileri tahmine dahil değildir.",
        "Yapay simüle verilerle eğitildiği için gerçek geoteknik projelerde nihai sıvılaşma tahkiki yerine yalnızca ön tarama aracı olarak değerlendirilmelidir.",
    ],
)