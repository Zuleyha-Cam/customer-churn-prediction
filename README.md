# Müşteri Ayrılma Tahmini - Makine Öğrenmesi

## Projenin Amacı

Bu projede müşterilerin bir abonelik hizmetinden ayrılıp ayrılmayacağını (churn) tahmin etmeye yönelik basit bir makine öğrenmesi uygulaması yapılmıştır.

Temel amaç, müşteriler hakkında bulunan bazı bilgilerden yararlanarak müşterinin aboneliğini devam ettirip ettirmeyeceğini tahmin etmektir.

Tahmin edilecek değişken `churn` olarak belirlenmiştir.

- `churn = 0` → Müşteri aboneliğini devam ettiriyor.
- `churn = 1` → Müşteri aboneliğinden ayrılıyor.

Proje kapsamında veri oluşturma, veri inceleme, veri ön işleme, özellik üretme, farklı makine öğrenmesi modelleri kullanma ve modellerin performanslarını karşılaştırma aşamaları uygulanmıştır.

---

## Kullanılan Teknolojiler

Projede Python kullanılmıştır.

Kullanılan temel kütüphaneler:

- NumPy: Rastgele ve sayısal verilerin oluşturulması
- Pandas: Veri setinin oluşturulması ve düzenlenmesi
- Scikit-learn: Veri bölme, ölçekleme ve makine öğrenmesi modellerinin uygulanması

Kullanılan makine öğrenmesi modelleri:

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree

# 1. Veri Setinin Oluşturulması

Projede hazır bir veri seti yerine NumPy kullanılarak 100 müşteriden oluşan yapay bir veri seti oluşturulmuştur.

Her müşterinin aşağıdaki özellikleri bulunmaktadır:

| Değişken | Açıklama |
|---|---|
| `yas` | Müşterinin yaşı |
| `gelir` | Müşterinin geliri |
| `abonelik_suresi` | Müşterinin abonelik süresi (ay) |
| `destek_talebi_sayisi` | Müşterinin destek ekibine yaptığı başvuru sayısı |
| `sehir` | Müşterinin bulunduğu şehir |
| `uyelik_tipi` | Müşterinin üyelik türü |
| `churn` | Müşterinin abonelikten ayrılıp ayrılmadığı |

Veri setinde toplam **100 müşteri** bulunmaktadır.

Rastgele verilerin her çalıştırmada değişmemesi için:

```python
np.random.seed(42)
```

kullanılmıştır. Bu sayede program tekrar çalıştırıldığında aynı rastgele değerler elde edilmektedir.


# 2. Sayısal Verilerin Oluşturulması

Müşterilerin yaşları 18 ile 65 arasında oluşturulmuştur.

Gelir değerleri 20.000 ile 150.000 arasında oluşturulmuştur.

Abonelik süresi 1 ile 48 ay arasında belirlenmiştir.

Destek talebi sayısı ise 0 ile 10 arasında oluşturulmuştur.


# 3. Kategorik Verilerin Oluşturulması

Müşterilerin şehir bilgileri için beş farklı şehir kullanılmıştır:

- İstanbul
- Ankara
- İzmir
- Bursa
- Gaziantep

Üyelik tipi için ise:

- Standart
- Premium
- VIP

olmak üzere üç farklı kategori kullanılmıştır.

Rastgele seçim yapmak için NumPy'nin `random.choice()` fonksiyonu kullanılmıştır.


# 4. Churn Değişkeninin Oluşturulması

Projede hedef değişken `churn` olarak belirlenmiştir.

Churn değerini tamamen rastgele oluşturmak yerine bazı müşteri özellikleriyle ilişkilendirmek için bir churn olasılığı oluşturulmuştur.

Aşağıdaki durumların müşterinin ayrılma ihtimalini artırdığı kabul edilmiştir:

- Destek talebi sayısının 5'ten fazla olması
- Abonelik süresinin 12 aydan kısa olması
- Gelirin 50.000 TL'den düşük olması

Buna göre müşteriler için ayrılma olasılığı hesaplanmış ve bu olasılığa göre `0` ve `1` değerlerinden oluşan `churn` değişkeni oluşturulmuştur.

- `0` → müşteri ayrılmadı
- `1` → müşteri ayrıldı

# 5. DataFrame Oluşturulması

Oluşturulan değişkenler Pandas kullanılarak tek bir DataFrame içerisinde birleştirilmiştir.

Başlangıçtaki veri setinin boyutu:

```text
(100, 7)
```

şeklindedir.

Yani başlangıçta 100 satır ve 7 sütun bulunmaktadır.


# 6. Veri Setinin İncelenmesi

İlk olarak veri setinin ilk 5 satırı incelenmiştir.

Daha sonra veri setinin boyutu ve churn dağılımı kontrol edilmiştir.

### Churn dağılımı

```text
0    73
1    27
```

şeklinde bulunmuştur.

Buna göre:

- 73 müşteri aboneliğini devam ettirmektedir.
- 27 müşteri aboneliğinden ayrılmaktadır.


# 7. Eksik Değer Kontrolü

Veri setinde eksik değer olup olmadığını kontrol etmek için `isnull().sum()` kullanılmıştır.

Kontrol sonucunda bütün sütunlarda eksik değer sayısı `0` olarak bulunmuştur.

Bu nedenle eksik değer temizleme işlemine gerek duyulmamıştır.

# 8. Özellik Üretimi

Veri setine yeni bir özellik eklemek amacıyla müşterinin geliri ile yaşı arasındaki oran kullanılmıştır.

```python
df["gelir_yas_orani"] = df["gelir"] / df["yas"]
```

Bu özellik müşterinin gelirinin yaşına oranını göstermektedir.

Bu işlem sonucunda modelin kullanabileceği ek bir özellik oluşturulmuştur.


# 9. Kategorik Değişkenlerin Dönüştürülmesi

Makine öğrenmesi modelleri şehir ve üyelik tipi gibi metin değerlerini doğrudan kullanamaz.

Bu nedenle `sehir` ve `uyelik_tipi` sütunlarına **One-Hot Encoding** uygulanmıştır.

Bu işlem sonucunda kategorik değişkenler 0 ve 1 değerlerinden oluşan ayrı sütunlara dönüştürülmüştür.

Örneğin şehir bilgileri:

- `sehir_Ankara`
- `sehir_Bursa`
- `sehir_Gaziantep`
- `sehir_İstanbul`
- `sehir_İzmir`

şeklinde sütunlara ayrılmıştır.

Encoding sonrasında veri setinde model için kullanılan özellik sayısı 13 olmuştur.


# 10. X ve y Değişkenlerinin Ayrılması

Makine öğrenmesi modelinde kullanılacak özellikler `X`, tahmin edilmek istenen hedef değişken ise `y` olarak ayrılmıştır.

```python
X = df.drop("churn", axis=1)
y = df["churn"]
```

Burada:

- `X` → müşterinin özellikleri
- `y` → müşterinin churn durumu

olmaktadır.

Son durumda:

```text
X boyutu: (100, 13)
y boyutu: (100,)
```

şeklindedir.
# 11. Train, Validation ve Test Verilerinin Oluşturulması

Modelin sadece eğitim verilerini ezberlemesini önlemek ve performansını daha doğru değerlendirmek için veri üç bölüme ayrılmıştır.

Kullanılan dağılım:

- %70 → Train
- %15 → Validation
- %15 → Test

Sonuç:

```text
Train       → 70 müşteri
Validation  → 15 müşteri
Test        → 15 müşteri
```

Veri dağılımındaki `churn` oranını mümkün olduğunca korumak amacıyla `stratify=y` kullanılmıştır.


# 12. Veri Ölçekleme

Veri içerisindeki değişkenlerin değer aralıkları birbirinden farklı olduğu için özellikle Logistic Regression ve KNN modellerinde StandardScaler kullanılmıştır.

Ölçekleme işlemi yalnızca eğitim verisi üzerinde `fit` edilmiştir. Validation ve test verilerinde ise yalnızca `transform` uygulanmıştır.

Bunun amacı test verisinin bilgisinin eğitim aşamasına sızmasını önlemektir.

# 13. Kullanılan Makine Öğrenmesi Modelleri

## 13.1 Logistic Regression

İlk model olarak Logistic Regression kullanılmıştır.

Validation Accuracy:

**%86,67**

olmuştur.

## 13.2 K-Nearest Neighbors (KNN)

İkinci model olarak KNN kullanılmıştır. `n_neighbors=5` kullanılmıştır.

Validation Accuracy:

**%73,33**

olmuştur.

## 13.3 Decision Tree

Üçüncü model olarak Decision Tree kullanılmıştır.

Modelde `max_depth=4` kullanılarak ağacın gereğinden fazla büyümesi ve eğitim verisini ezberlemesi engellenmeye çalışılmıştır.

Validation Accuracy:

**%66,67**

olmuştur.


# 14. Model Karşılaştırması

Validation sonuçları:

| Model | Validation Accuracy |
|---|---:|
| Logistic Regression | **%86,67** |
| KNN | %73,33 |
| Decision Tree | %66,67 |

Validation sonuçlarına göre en yüksek doğruluk Logistic Regression modelinde elde edilmiştir.

Bu nedenle final test değerlendirmesi için **Logistic Regression** seçilmiştir.


# 15. Test Sonuçları

Seçilen Logistic Regression modeli daha önce kullanılmamış test verisi üzerinde değerlendirilmiştir.

Sonuçlar:

| Metrik | Sonuç |
|---|---:|
| Accuracy | **%80** |
| Precision | **%66,67** |
| Recall | **%50** |
| F1-Score | **%57,14** |


# 16. Confusion Matrix

Test sonucunda elde edilen confusion matrix:

```text
[[10  1]
 [ 2  2]]
```

şeklindedir.

Buna göre:

- **TN = 10:** Churn etmeyecek 10 müşteri doğru tahmin edilmiştir.
- **FP = 1:** Churn etmeyecek 1 müşteri yanlışlıkla churn olarak tahmin edilmiştir.
- **FN = 2:** Churn edecek 2 müşteri kaçırılmıştır.
- **TP = 2:** Churn edecek 2 müşteri doğru tahmin edilmiştir.


# 17. Model Performansının Yorumlanması

Modelin test accuracy değeri **%80** olmuştur. Test setindeki 15 müşterinin 12 tanesi doğru tahmin edilmiştir.

Precision değeri **%66,67**'dir. Modelin churn edeceğini tahmin ettiği müşterilerin yaklaşık üçte ikisi gerçekten churn etmiştir.

Recall değeri **%50** olmuştur. Bu değer, gerçek churn müşterilerinin yarısının model tarafından doğru şekilde yakalandığını göstermektedir.

F1-Score değeri ise **%57,14** olarak bulunmuştur. Bu değer precision ve recall arasındaki dengeyi göstermektedir.

Model genel doğruluk açısından kabul edilebilir bir sonuç vermesine rağmen, churn edecek müşterileri yakalama konusunda geliştirilebilir.


# 18. Sonuç

Bu projede müşterilerin abonelikten ayrılma durumunu tahmin etmek amacıyla basit bir makine öğrenmesi uygulaması gerçekleştirilmiştir.

İlk olarak 100 müşteriden oluşan yapay bir veri seti oluşturulmuş, daha sonra veri seti incelenmiş ve eksik değer kontrolü yapılmıştır.

Kategorik değişkenler One-Hot Encoding yöntemi ile sayısal hale getirilmiş ve `gelir_yas_orani` isimli yeni bir özellik oluşturulmuştur.

Veri Train, Validation ve Test olmak üzere üç bölüme ayrılmıştır.

Üç farklı model denenmiştir:

- Logistic Regression
- KNN
- Decision Tree

Validation sonuçlarında en başarılı model **Logistic Regression** olmuştur.

Logistic Regression test verisinde:

- **%80 Accuracy**
- **%66,67 Precision**
- **%50 Recall**
- **%57,14 F1-Score**

elde etmiştir.

Sonuçlara göre modelin genel tahmin başarısı kabul edilebilir düzeydedir. Ancak özellikle Recall değerinin %50 olması, churn edecek müşterilerin önemli bir bölümünün kaçırıldığını göstermektedir.
Gerçek bir müşteri kaybı tahmin sisteminde daha fazla veri kullanılması, farklı özelliklerin eklenmesi, model parametrelerinin ayarlanması ve farklı makine öğrenmesi algoritmalarının denenmesiyle modelin performansı geliştirilebilir.

