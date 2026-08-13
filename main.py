"""
Müşteri Ayrılma Tahmini - Makine Öğrenmesi Ara Ödevi

Amaç:
Müşterilerin abonelikten ayrılıp ayrılmayacağını (churn)
temel makine öğrenmesi modelleri kullanarak tahmin etmek.

Kullanılan kütüphaneler:
- pandas
- numpy
- scikit-learn
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# 1. VERİ SETİNİN OLUŞTURULMASI


np.random.seed(42)

yas = np.random.randint(18, 66, 100)

gelir = np.random.randint(20000, 150001, 100)

abonelik_suresi = np.random.randint(1, 49, 100)

destek_talebi_sayisi = np.random.randint(0, 11, 100)

sehirler = [
    "İstanbul",
    "Ankara",
    "İzmir",
    "Bursa",
    "Gaziantep"
]

sehir = np.random.choice(sehirler, 100)

uyelik_tipleri = [
    "Standart",
    "Premium",
    "VIP"
]

uyelik_tipi = np.random.choice(uyelik_tipleri, 100)



# 2. CHURN DEĞİŞKENİNİN OLUŞTURULMASI

churn_olasilik = (
    (destek_talebi_sayisi > 5) * 0.4
    + (abonelik_suresi < 12) * 0.3
    + (gelir < 50000) * 0.2
)

churn = (
    np.random.rand(100) < churn_olasilik
).astype(int)



# 3. DATAFRAME OLUŞTURULMASI

df = pd.DataFrame({
    "yas": yas,
    "gelir": gelir,
    "abonelik_suresi": abonelik_suresi,
    "destek_talebi_sayisi": destek_talebi_sayisi,
    "sehir": sehir,
    "uyelik_tipi": uyelik_tipi,
    "churn": churn
})



# 4. VERİ SETİNİN İNCELENMESİ


print("İlk 5 satır:")
print(df.head())

print("\nVeri setinin boyutu:")
print(df.shape)

print("\nChurn dağılımı:")
print(df["churn"].value_counts())

print("\nEksik değerler:")
print(df.isnull().sum())



# 5. ÖZELLİK ÜRETİMİ


df["gelir_yas_orani"] = df["gelir"] / df["yas"]



# 6. KATEGORİK DEĞİŞKENLERİN DÖNÜŞTÜRÜLMESİ


df = pd.get_dummies(
    df,
    columns=["sehir", "uyelik_tipi"],
    dtype=int
)



# 7. X VE y AYRIMI


X = df.drop("churn", axis=1)
y = df["churn"]

print("\nX boyutu:", X.shape)
print("y boyutu:", y.shape)



# 8. TRAIN / VALIDATION / TEST AYRIMI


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

print("\nTrain:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)


# 9. ÖLÇEKLEME


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

X_test_scaled = scaler.transform(X_test)


# 10. LOGISTIC REGRESSION


logistic_model = LogisticRegression(
    random_state=42
)

logistic_model.fit(
    X_train_scaled,
    y_train
)

y_val_pred_logistic = logistic_model.predict(
    X_val_scaled
)

logistic_val_accuracy = accuracy_score(
    y_val,
    y_val_pred_logistic
)



# 11. KNN


knn_model = KNeighborsClassifier(
    n_neighbors=5
)

knn_model.fit(
    X_train_scaled,
    y_train
)

y_val_pred_knn = knn_model.predict(
    X_val_scaled
)

knn_val_accuracy = accuracy_score(
    y_val,
    y_val_pred_knn
)


# 12. DECISION TREE


decision_tree_model = DecisionTreeClassifier(
    random_state=42,
    max_depth=4
)

decision_tree_model.fit(
    X_train,
    y_train
)

y_val_pred_tree = decision_tree_model.predict(
    X_val
)

tree_val_accuracy = accuracy_score(
    y_val,
    y_val_pred_tree
)



# 13. MODEL KARŞILAŞTIRMASI


print("\n========== MODEL KARŞILAŞTIRMASI ==========")

print(
    "Logistic Regression Validation Accuracy:",
    logistic_val_accuracy
)

print(
    "KNN Validation Accuracy:",
    knn_val_accuracy
)

print(
    "Decision Tree Validation Accuracy:",
    tree_val_accuracy
)



# 14. EN İYİ MODELİN TEST EDİLMESİ


# Validation sonucuna göre Logistic Regression seçildi.

y_test_pred = logistic_model.predict(
    X_test_scaled
)



# 15. TEST SONUÇLARI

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

test_confusion_matrix = confusion_matrix(
    y_test,
    y_test_pred
)


print("\n========== TEST SONUÇLARI ==========")

print("\nConfusion Matrix:")
print(test_confusion_matrix)

print("\nAccuracy:", test_accuracy)

print("Precision:", test_precision)

print("Recall:", test_recall)

print("F1-Score:", test_f1)



# 16. SONUÇ


print("\n========== SONUÇ ==========")

print(
    "Validation sonuçlarına göre en başarılı model: "
    "Logistic Regression"
)

print(
    "Test Accuracy:",
    test_accuracy
)

print(
    "Test Precision:",
    test_precision
)

print(
    "Test Recall:",
    test_recall
)

print(
    "Test F1-Score:",
    test_f1
)