# -*- coding: utf-8 -*-
"""
BETON MODÜLÜ — Beton Basınç Dayanımı (MPa) Tahmini Eğitim Betiği

Çalıştırma (depo klasöründen):   python modules/beton/train.py
Üretmesi gereken dosyalar:        modules/beton/model/model.joblib ve meta.json
Sonra test edin:                  python tools/test_modul.py beton
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.yardimci import cv_olc, model_kaydet, taban_olc, veri_yukle

# ============================================================================
# PARAMETRELER — Değiştirilebilir tüm ayarlar
# ============================================================================
PARAMETRELER = {
    "ridge": {
        "alpha": 1.0,  # L2 düzenlileştirme katsayısı
    },
    "rastgele_orman": {
        "n_estimators": 300,     # Ağaç sayısı
        "max_depth": None,       # Maksimum ağaç derinliği
        "min_samples_leaf": 2,   # Yapraktaki en az örnek sayısı
        "max_features": 1.0,     # Bölünmede kullanılacak özellik oranı
    },
    "gradient_boosting": {
        "n_estimators": 300,     # Ardışık ağaç sayısı
        "learning_rate": 0.05,   # Öğrenme hızı
        "max_depth": 4,          # Ağaç derinliği
        "subsample": 0.85,       # Alt örnekleme oranı
        "min_samples_leaf": 3,   # Yapraktaki en az örnek sayısı
    },
    "mlp_sinir_agi": {
        "hidden_layer_sizes": (64, 32),  # Gizli katman nöron sayıları
        "alpha": 0.05,                   # L2 ceza katsayısı
        "learning_rate_init": 0.005,     # Başlangıç öğrenme hızı
        "max_iter": 1500,                # Maksimum iterasyon sayısı
        "early_stopping": False,         # Küçük veri setinde tam eğitim için kapalı
        "random_state": 42,
    },
}

MODUL = "beton"
X, y, gruplar = veri_yukle(MODUL)

# 1) Ön işleme: Tüm girdiler sayısaldır; StandardScaler Pipeline içinde uygulanır
sayi = X.select_dtypes(include="number").columns.tolist()
on_isleme = ColumnTransformer([
    ("sayi", StandardScaler(), sayi),
])

# 2) Aday modeller (Sinir ağı hedefi StandardScaler ile ölçekler; log kullanılmaz)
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
    "MLPRegressor + hedef ölçekleme": TransformedTargetRegressor(
        regressor=Pipeline([
            ("on", on_isleme),
            ("model", MLPRegressor(**PARAMETRELER["mlp_sinir_agi"])),
        ]),
        transformer=StandardScaler(),
    ),
}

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
elif "Gradient Boosting" in secilen:
    model_ayarlari = PARAMETRELER["gradient_boosting"]
else:
    model_ayarlari = PARAMETRELER["mlp_sinir_agi"]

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
        "hedef_donusumu": "StandardScaler" if "MLP" in secilen else "yok",
        "cv": "KFold(5, shuffle=True, random_state=42)",
        **model_ayarlari,
    },
    sinirlar=[
        "Eğitim verisi yalnızca 400 yapay beton karışımı örneğinden oluşur; eğitim aralığının dışındaki aşırı katkı oranlarında veya çok ileri kür yaşlarında tahmin hatası artabilir.",
        "Model yalnızca bileşen kütlelerini ve numune yaşını dikkate alır; çimento sınıfı (CEM I/II), kür sıcaklığı, nem ve agrega granülometrisi gibi etkenler tahmine dahil değildir.",
        "Gerçek şantiye ve laboratuvar koşullarında döküm ve sıkıştırma kalitesindeki değişimler nedeniyle model sonuçları doğrudan mühendislik tasarımı yerine ön değerlendirme amacıyla kullanılmalıdır.",
    ],
)