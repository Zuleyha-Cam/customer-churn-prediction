"""
Müşteri Ayrılma Tahmini - Makine Öğrenmesi Final Projesi

Amaç:
Müşterilerin bir abonelik hizmetinden ayrılıp ayrılmayacağını
(churn) makine öğrenmesi kullanarak tahmin etmek.

Kullanılan kütüphaneler:
- pandas
- numpy
- scikit-learn

Çalıştırma:
1. Gerekli kütüphaneleri yükleyin:
   pip install -r requirements.txt

2. Programı çalıştırın:
   python main.py
"""

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# =========================================================
# 1. VERİ SETİNİ OLUŞTURMA / OKUMA
# =========================================================

np.random.seed(42)

dosya_adi = "customer_churn.csv"

# Veri seti yoksa veya 200 satırdan azsa yeni veri oluştur.
if not os.path.exists(dosya_adi):

    veri_olustur = True

else:

    mevcut_veri = pd.read_csv(dosya_adi)

    if len(mevcut_veri) < 200:
        veri_olustur = True
    else:
        veri_olustur = False


if veri_olustur:

    n = 300

    yas = np.random.randint(18, 66, n)
    gelir = np.random.randint(20000, 150001, n)
    abonelik_suresi = np.random.randint(1, 49, n)
    destek_talebi_sayisi = np.random.randint(0, 11, n)

    sehirler = [
        "İstanbul",
        "Ankara",
        "İzmir",
        "Bursa",
        "Gaziantep"
    ]

    uyelik_tipleri = [
        "Standart",
        "Premium",
        "VIP"
    ]

    sehir = np.random.choice(sehirler, n)
    uyelik_tipi = np.random.choice(uyelik_tipleri, n)

    # Churn olasılığını etkileyen basit bir skor oluşturuyoruz.
    skor = (
        0.32 * destek_talebi_sayisi
        - 0.055 * abonelik_suresi
        - 0.000004 * (gelir - 70000)
        + 0.7 * (uyelik_tipi == "Standart")
        + 0.5 * (yas < 25)
        - 2.0
    )

    churn_olasilik = 1 / (1 + np.exp(-skor))

    churn = (
        np.random.rand(n) < churn_olasilik
    ).astype(int)

    df = pd.DataFrame({
        "yas": yas,
        "gelir": gelir,
        "abonelik_suresi": abonelik_suresi,
        "destek_talebi_sayisi": destek_talebi_sayisi,
        "sehir": sehir,
        "uyelik_tipi": uyelik_tipi,
        "churn": churn
    })

    df.to_csv(
        dosya_adi,
        index=False,
        encoding="utf-8-sig"
    )

else:

    df = pd.read_csv(dosya_adi)


# =========================================================
# 2. VERİ SETİNİ İNCELEME
# =========================================================

print("\n" + "=" * 60)
print("VERİ SETİ İNCELEME")
print("=" * 60)

print("\nİlk 5 satır:")
print(df.head())

print("\nSatır ve sütun sayısı:")
print(df.shape)

print("\nVeri tipleri:")
print(df.dtypes)

print("\nTemel istatistikler:")
print(df.describe())

print("\nEksik değer kontrolü:")
print(df.isnull().sum())

print("\nChurn dağılımı:")
print(df["churn"].value_counts())


# =========================================================
# 3. EKSİK DEĞERLER
# =========================================================

# Bu veri setinde eksik değer varsa sayısal değerleri medyan,
# kategorik değerleri ise mod ile dolduruyoruz.

sayisal_kolonlar = [
    "yas",
    "gelir",
    "abonelik_suresi",
    "destek_talebi_sayisi"
]

kategorik_kolonlar = [
    "sehir",
    "uyelik_tipi"
]

for kolon in sayisal_kolonlar:

    if df[kolon].isnull().sum() > 0:
        df[kolon] = df[kolon].fillna(
            df[kolon].median()
        )


for kolon in kategorik_kolonlar:

    if df[kolon].isnull().sum() > 0:
        df[kolon] = df[kolon].fillna(
            df[kolon].mode()[0]
        )


# =========================================================
# 4. AYKIRI DEĞERLERİ İNCELEME
# =========================================================

print("\n" + "=" * 60)
print("AYKIRI DEĞER İNCELEMESİ")
print("=" * 60)

for kolon in sayisal_kolonlar:

    q1 = df[kolon].quantile(0.25)
    q3 = df[kolon].quantile(0.75)

    iqr = q3 - q1

    alt_sinir = q1 - 1.5 * iqr
    ust_sinir = q3 + 1.5 * iqr

    aykiri_sayi = (
        (df[kolon] < alt_sinir)
        |
        (df[kolon] > ust_sinir)
    ).sum()

    print(
        f"{kolon}: {aykiri_sayi} aykırı değer"
    )

# Veri setindeki değerler gerçekçi aralıklarda olduğu için
# aykırı değerleri silmek yerine inceleyip koruyoruz.


# =========================================================
# 5. ÖZNİTELİK MÜHENDİSLİĞİ
# =========================================================

print("\n" + "=" * 60)
print("ÖZNİTELİK MÜHENDİSLİĞİ")
print("=" * 60)

# Yeni özellik 1:
# Abonelik süresine göre destek talebi oranı.
df["destek_talebi_orani"] = (
    df["destek_talebi_sayisi"]
    / df["abonelik_suresi"]
)

# Yeni özellik 2:
# Gelirin yaşa oranı.
df["gelir_yas_orani"] = (
    df["gelir"] / df["yas"]
)

# Yeni özellik 3:
# 12 aydan kısa süredir müşteri olanları belirleme.
df["kisa_sureli_musteri"] = (
    df["abonelik_suresi"] <= 12
).astype(int)

print("Oluşturulan özellikler:")
print("- destek_talebi_orani")
print("- gelir_yas_orani")
print("- kisa_sureli_musteri")


# =========================================================
# 6. KATEGORİK DEĞİŞKENLERİ ENCODING
# =========================================================

df = pd.get_dummies(
    df,
    columns=["sehir", "uyelik_tipi"],
    dtype=int
)


# =========================================================
# 7. HEDEF DEĞİŞKEN
# =========================================================

# Problem türü: Sınıflandırma
#
# churn = 0 -> müşteri ayrılmadı
# churn = 1 -> müşteri ayrıldı

X = df.drop("churn", axis=1)
y = df["churn"]


print("\nEncoding sonrası özellik sayısı:", X.shape[1])


# =========================================================
# 8. TRAIN - VALIDATION - TEST AYRIMI
# =========================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


print("\n" + "=" * 60)
print("VERİ AYRIMI")
print("=" * 60)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# =========================================================
# 9. ÖZNİTELİK SEÇİMİ
# =========================================================

# En fazla 10 önemli özelliği seçiyoruz.
k = min(10, X_train.shape[1])


# =========================================================
# 10. MODELLER
# =========================================================

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("selection", SelectKBest(
            score_func=f_classif,
            k=k
        )),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]),

    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("selection", SelectKBest(
            score_func=f_classif,
            k=k
        )),
        ("model", KNeighborsClassifier(
            n_neighbors=5
        ))
    ]),

    "Decision Tree": Pipeline([
        ("selection", SelectKBest(
            score_func=f_classif,
            k=k
        )),
        ("model", DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("selection", SelectKBest(
            score_func=f_classif,
            k=k
        )),
        ("model", RandomForestClassifier(
            n_estimators=150,
            random_state=42
        ))
    ])
}


# =========================================================
# 11. MODEL KARŞILAŞTIRMA
# =========================================================

print("\n" + "=" * 60)
print("MODEL KARŞILAŞTIRMASI")
print("=" * 60)

validation_sonuclari = {}

for isim, model in models.items():

    # Modeli train verisiyle eğit.
    model.fit(X_train, y_train)

    # Validation tahmini.
    y_val_pred = model.predict(X_val)

    accuracy = accuracy_score(
        y_val,
        y_val_pred
    )

    precision = precision_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    validation_sonuclari[isim] = f1

    print("\n" + isim)
    print(f"Accuracy : {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall   : {recall:.2%}")
    print(f"F1-Score : {f1:.2%}")


# En yüksek validation F1 skoruna sahip modeli seç.
en_iyi_model_adi = max(
    validation_sonuclari,
    key=validation_sonuclari.get
)

print(
    "\nValidation sonucuna göre en iyi model:",
    en_iyi_model_adi
)


# =========================================================
# 12. CROSS VALIDATION
# =========================================================

print("\n" + "=" * 60)
print("5-FOLD CROSS VALIDATION")
print("=" * 60)

for isim, model in models.items():

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="f1"
    )

    print(
        f"{isim}: "
        f"{cv_scores.mean():.2%}"
    )


# =========================================================
# 13. HİPERPARAMETRE AYARLAMA
# =========================================================

print("\n" + "=" * 60)
print("GRID SEARCH")
print("=" * 60)


parametreler = {

    "Logistic Regression": {
        "model__C": [0.1, 1, 10]
    },

    "KNN": {
        "model__n_neighbors": [3, 5, 7]
    },

    "Decision Tree": {
        "model__max_depth": [2, 3, 4, 5]
    },

    "Random Forest": {
        "model__n_estimators": [100, 150],
        "model__max_depth": [3, 5, None]
    }
}


grid_search = GridSearchCV(
    estimator=models[en_iyi_model_adi],
    param_grid=parametreler[en_iyi_model_adi],
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid_search.fit(
    X_train,
    y_train
)

print("En iyi parametreler:")
print(grid_search.best_params_)

print(
    f"En iyi CV F1: "
    f"{grid_search.best_score_:.2%}"
)


# =========================================================
# 14. TEST SONUÇLARI
# =========================================================

en_iyi_model = grid_search.best_estimator_

y_test_pred = en_iyi_model.predict(X_test)

test_accuracy = accuracy_score(
    y_test,
    y_test_pred
)

test_precision = precision_score(
    y_test,
    y_test_pred,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    y_test_pred,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    y_test_pred,
    zero_division=0
)


print("\n" + "=" * 60)
print("TEST SONUÇLARI")
print("=" * 60)

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    y_test_pred
))

print(f"\nAccuracy : {test_accuracy:.2%}")
print(f"Precision: {test_precision:.2%}")
print(f"Recall   : {test_recall:.2%}")
print(f"F1-Score : {test_f1:.2%}")


# =========================================================
# 15. ÖZNİTELİKLERİN ÖNEMİ
# =========================================================

print("\n" + "=" * 60)
print("ÖZNİTELİKLERİN ÖNEMİ")
print("=" * 60)

selection = en_iyi_model.named_steps["selection"]

secili_ozellikler = X.columns[
    selection.get_support()
]

model = en_iyi_model.named_steps["model"]


if hasattr(model, "feature_importances_"):

    onemler = model.feature_importances_

    tablo = pd.DataFrame({
        "ozellik": secili_ozellikler,
        "onem": onemler
    })

    tablo = tablo.sort_values(
        "onem",
        ascending=False
    )

    print(tablo)


elif hasattr(model, "coef_"):

    katsayilar = model.coef_[0]

    tablo = pd.DataFrame({
        "ozellik": secili_ozellikler,
        "katsayi": katsayilar
    })

    tablo = tablo.sort_values(
        "katsayi",
        ascending=False
    )

    print(tablo)


# =========================================================
# 16. SONUÇ
# =========================================================

print("\n" + "=" * 60)
print("SONUÇ")
print("=" * 60)

print(
    f"En başarılı model: {en_iyi_model_adi}"
)

print(
    "Model, müşterilerin abonelikten ayrılma "
    "durumunu tahmin etmek için kullanılmıştır."
)

print(
    "Özellikle destek talepleri, abonelik süresi, "
    "gelir ve oluşturulan yeni özellikler "
    "model açısından değerlendirilmektedir."
)

print(
    "\nModelin sınırlılığı: "
    "Veri seti örnek olarak oluşturulduğu için "
    "gerçek müşteri davranışlarını tamamen temsil etmeyebilir."
)

print("\nProje başarıyla tamamlandı.")