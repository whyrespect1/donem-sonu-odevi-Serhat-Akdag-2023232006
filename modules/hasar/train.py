# -*- coding: utf-8 -*-
"""
HASAR MODÜLÜ — Bina Hasar Seviyesi Sınıflandırma Eğitim Betiği

Çalıştırma (depo klasöründen):   python modules/hasar/train.py
Üretmesi gereken dosyalar:        modules/hasar/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py hasar
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — Değiştirilebilir tüm ayarlar
# ============================================================================
PARAMETRELER = {
    "lojistik_regresyon": {
        "C": 1.0,                 # Ters düzenlileştirme katsayısı
        "class_weight": None,     # Sınıf ağırlıklandırması
        "max_iter": 1000,         # Maksimum iterasyon
    },
    "rastgele_orman": {
        "n_estimators": 300,      # Ağaç sayısı
        "max_depth": None,        # Maksimum derinlik
        "min_samples_leaf": 2,    # Yapraktaki en az örnek sayısı
        "max_features": "sqrt",   # Bölünmede bakılacak özellik sayısı
        "class_weight": None,     # Sınıf ağırlıklandırması
    },
    "gradient_boosting": {
        "n_estimators": 250,      # Ardışık ağaç sayısı
        "learning_rate": 0.05,    # Öğrenme hızı
        "max_depth": 3,           # Ağaç derinliği
        "subsample": 0.85,        # Alt örnekleme oranı
    },
}

MODUL = "hasar"
X, y, gruplar = veri_yukle(MODUL)

# 1) Ön işleme: Kategorik sütunlar OneHotEncoder, sayısal sütunlar StandardScaler ile dönüştürülür
kategori = X.select_dtypes(exclude="number").columns.tolist()
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("kategori", OneHotEncoder(handle_unknown="ignore"), kategori),
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday sınıflandırıcı modeller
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

# 3) En yüksek doğruluk (accuracy) skoruna sahip adayı seç, tüm veriyle eğit ve kaydet
secilen = max(sonuclar, key=lambda a: sonuclar[a]["accuracy"])
print(f"\nSeçilen model: {secilen} (CV Accuracy = {sonuclar[secilen]['accuracy']:.4f})")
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
        "on_isleme": "OneHotEncoder + StandardScaler",
        "cv": "StratifiedKFold(5, shuffle=True, random_state=42)",
        **model_ayarlari,
    },
    sinirlar=[
        "Eğitim verisi 400 yapay yapı gözleminden oluşur; komşu hasar sınıfları arasındaki geçiş bölgelerinde model bir sınıf yanılma payıyla tahmin üretebilir.",
        "Model yalnızca tablodaki özet yapısal ve sismik göstergeleri kullanır; taşıyıcı sistem düzensizlikleri, malzeme dayanımı ve detaylı kolon-kiriş birleşim kusurları modelde yer almaz.",
        "Eğitim aralığının dışındaki aşırı yer ivmesi (PGA) veya yüksek deformasyon değerlerinde sınıf olasılıkları belirsizleşebilir.",
    ],
)