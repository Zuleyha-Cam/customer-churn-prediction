# Customer Churn Prediction

## Projenin Amacı

Bu projede müşterilerin bir abonelik hizmetinden ayrılıp ayrılmayacağı tahmin edilmeye çalışılmıştır. Problem bir **sınıflandırma problemidir**.

Modelin tahmin ettiği hedef değişken `churn` değeridir.

- `0`: Müşteri abonelikten ayrılmadı.
- `1`: Müşteri abonelikten ayrıldı.

## Veri Seti

Projede 300 müşteriden oluşan örnek bir veri seti kullanılmıştır. Veri seti proje çalıştırıldığında `customer_churn.csv` olarak oluşturulur.

Kullanılan temel değişkenler:

- `yas`
- `gelir`
- `abonelik_suresi`
- `destek_talebi_sayisi`
- `sehir`
- `uyelik_tipi`
- `churn`

Veri setinde eksik değer kontrolü yapılmıştır.

## Veri Ön İşleme

Projede aşağıdaki işlemler uygulanmıştır:

1. Veri setinin ilk satırları ve boyutu incelenmiştir.
2. Veri tipleri ve temel istatistikler kontrol edilmiştir.
3. Eksik değer kontrolü yapılmıştır.
4. Aykırı değerler IQR yöntemiyle incelenmiştir.
5. Şehir ve üyelik tipi değişkenleri One-Hot Encoding ile sayısal hale getirilmiştir.
6. Logistic Regression ve KNN için StandardScaler kullanılmıştır.

## Öznitelik Mühendisliği

Modelin kullanabileceği yeni bilgiler oluşturmak için üç yeni özellik üretilmiştir:

- `destek_talebi_orani`: Destek talebi sayısının abonelik süresine oranı.
- `gelir_yas_orani`: Gelirin yaşa oranı.
- `kisa_sureli_musteri`: Abonelik süresi 12 ay veya daha az olan müşterileri gösteren değişken.

## Öznitelik Seçimi

Özellik sayısını azaltmak ve modelin daha anlamlı değişkenlerle çalışmasını sağlamak için `SelectKBest` ve `f_classif` kullanılmıştır.

Model eğitiminde en iyi 10 özellik seçilmiştir.

## Veri Ayrımı

Veri:

- %70 Train
- %15 Validation
- %15 Test

olarak ayrılmıştır.

Sınıflandırma problemi olduğu için `stratify` kullanılmıştır.

## Kullanılan Modeller

Dört farklı model denenmiştir:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree
4. Random Forest

Modeller validation verisi üzerinde karşılaştırılmıştır.

Ayrıca eğitim verisi üzerinde 5-Fold Cross Validation uygulanmıştır.

## Hiperparametre Ayarlama

Validation sonucunda en başarılı model seçildikten sonra `GridSearchCV` kullanılarak hiperparametre ayarlaması yapılmıştır.

Grid Search sırasında 5-Fold Cross Validation kullanılmış ve seçim metriği olarak F1-Score tercih edilmiştir.

## Sonuçların Değerlendirilmesi

Validation sonuçlarında F1-Score dikkate alındığında Random Forest en başarılı model olarak seçilmiştir.

Grid Search sonrasında en iyi parametreler:

- `n_estimators = 100`
- `max_depth = 3`
- `min_samples_split = 2`
- `class_weight = balanced`

Test sonuçları:

- Accuracy: **82.22%**
- Precision: **60.00%**
- Recall: **60.00%**
- F1-Score: **60.00%**

Confusion Matrix:

```text
[[31  4]
 [ 4  6]]
```

Random Forest modelinde en önemli özellikler arasında `destek_talebi_sayisi`, `destek_talebi_orani` ve `abonelik_suresi` öne çıkmıştır.

Churn probleminde sadece Accuracy değerine bakmak yeterli değildir. Özellikle ayrılacak müşterileri yakalayabilmek önemli olduğu için Precision, Recall ve F1-Score da dikkate alınmıştır.

## Modelin Sınırlılıkları

Bu projede kullanılan veri seti eğitim amacıyla oluşturulmuş örnek bir veri setidir. Gerçek bir şirket verisi olmadığı için elde edilen sonuçlar gerçek müşteriler için doğrudan genellenemez.

Daha büyük ve gerçek bir veri seti kullanılması, farklı özelliklerin eklenmesi ve daha fazla model denenmesi sonuçları geliştirebilir.

## Nasıl Çalıştırılır?

Önce gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

Daha sonra:

```bash
python main.py
```

komutuyla projeyi çalıştırabilirsiniz.
