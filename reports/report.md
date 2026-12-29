# Spotify Playlistleri İçerisinde Bulunan Şarkıların Türlerini Sınıflandırma

## 1. Problem ve veri seti

### 1.1 Problem

Bu projede çalma listesinde bulunan bir şarkının bulunduğu çalma listesinin türü tahmin ediliyor. Hedef değişken playlist_genre; sınıflar edm, latin, pop, r&b, rap ve rock. Her satır 6 olası sınıftan biri olabileceği için bu problem çok sınıflı sınıflandırmadır.

Girdi olarak on iki ses özelliği kullanılıyor: danceability, energy, key, loudness, mode, speechiness, acousticness, instrumentalness, liveness, valence, tempo ve duration. Bu özellikler ses sinyalinin bazı yönlerini tanımlar. Sözleri, çıkış dönemini, dinleyici geçmişini veya playlist bağlamını içermez.

### 1.2 Veri seti

Veri, Kaggle'daki [30000 Spotify Songs](https://www.kaggle.com/datasets/joebeachcapital/30000-spotify-songs) veri setinden alınmıştır. 32833 satır ve 23 sütun içerir. Hedef ve planda belirtilen on iki ses özelliği mevcuttur. Ham tür sayıları Tablo 1'de gösterilmiştir.

**Tablo 1. Ham veri setindeki playlist türü sayıları.**

| Playlist türü | Satır sayısı |
| ------------- | -----------: |
| edm           |         6043 |
| latin         |         5155 |
| pop           |         5507 |
| r&b           |         5431 |
| rap           |         5746 |
| rock          |         4951 |

![Playlist genre counts](figures/01_class_distribution.png)
**Şekil 1.** Ham CSV'deki playlist türü başına satır sayısı (`reports/figures/01_class_distribution.png`).

Sınıf sayıları birbirine yakındır ama eşit değildir. Etiketler parçaların direkt olarak türlerini değil, bulundukları playlistlerin türünü yansıtır. Aynı parça farklı tür etiketli playlistlerde yer alabildiğinden etiket örtüşmesi beklenebilir.

## 2. Keşif ve ön işleme

### 2.1 Özellik dağılımları ve ilişkiler

Şekil 2'deki histogramlardan görüldüğü üzere özniteliklerin dağılımı birbirinden farklıdır. Instrumentalness ve speechiness başta olmak üzere bazı özellikler sıfıra yakın değerlerde yoğunlaşmıştır. Şekil 3'te türler için gösterilen kutu grafikleri benzerdir; bu dört özellik tek başına her tür için net bir sınır oluşturmamaktadır. Şekil 4'te görüldüğü üzere energy ile loudness en güçlü pozitif ikili korelasyona sahiptir (yaklaşık 0,677); energy ile acousticness ilişkisi ise en güçlü negatiftir (yaklaşık -0,540).

![Audio feature histograms](figures/02_feature_histograms.png)
**Şekil 2.** Ses özelliklerinin histogramları (`reports/figures/02_feature_histograms.png`).

![Audio features by genre](figures/03_genre_boxplots.png)
**Şekil 3.** Türe göre danceability, energy, acousticness ve valence. Okunabilirlik için aykırı değer işaretleri gizlenmiştir; veri satırları silinmemiştir (`reports/figures/03_genre_boxplots.png`).

![Audio feature correlation heatmap](figures/04_correlation_heatmap.png)
**Şekil 4.** İkili korelasyon matrisi (`reports/figures/04_correlation_heatmap.png`).

Çeyrekler arası aralık (IQR) kuralı, bir özelliğin ortalamasına göre uzakta kalan örnekleri bulur. Bazı şarkıların değerleri bu uç noktalarda olabileceği için satırlar tutulmuştur. Alan kontrollerinde bir `tempo == 0` değeri bulundu, ileride cross-validation esnasında medyan ile doldurulacak.

### 2.2 Yinelenen parçalar ve ön işleme

Bir `track_id` birden çok playlist içerisinde görünüyordu. Tüm satırları tutmak o parçanın train ve test kümelerine düşmesine yol açabilirdi. Bu sebeple her `track_id` için ilk satır tutuldu; böylece 32833 satır 28356 satııra indi ve 4477 satır çıkarıldı.

Tek `tempo == 0` değeri eksik olarak işaretlendi. Her cross-validation turunda o eğitim kümesindeki medyan ile doldurulacaktır. Sayısal özellikler StandardScaler ile ölçeklenir. `key` kategorik kabul edilip one-hot kodlanır; böylece her perde ayrı bir nominal değer kabul edilir ve etiketler arasında yapay sayısal mesafe varsayılmaz.

Seed 42 ile yapılan 80/20 bölme 22684 eğitim ve 5672 test satırı üretti. Stratification, tür oranlarını iki kümede de benzer tutar. Train ve test arasında ortak ID bulunmadı. Test kümesi ön işleme ve parametre seçimine katılmadı.

## 3. Yöntemler

### 3.1 Modeller

Dört model karşılaştırıldı. DummyClassifier eğitim verisindeki en sık türü her zaman tahmin eder ve baseline oluşturur. k-Nearest Neighbors (kNN), özellik uzayındaki yakın şarkıların etiketlerine göre tahmin yapar. Random Forest çok sayıda karar ağacını birleştirir ve sayısal özelliklerde ölçekleme gerektirmez. RBF Support Vector Machine (SVM) doğrusal olmayan sınıf sınırları öğrenir; uzaklık hesabı nedeniyle ölçekleme önemlidir.

### 3.2 Cross-validation ve ölçütler

Eğitim verisinde beş katlı stratified cross-validation kullanıldı. Her turda beş katın dördü model ve ön işlemenin öğrenilmesi, beşincisi değerlendirme için kullanıldı. Tür oranları katlar arasında benzer tutuldu. Her turda model pipeline'ı yeniden kuruldu; scaler ve imputer(eksik değer doldurma adımı) yalnızca o turun eğitim kısmına uyarlandı.

Ana ölçüt macro-F1. Her tür için F1 hesaplanır ve türler eşit ağırlıkla ortalanır. Accuracy ikincil olarak raporlandı. Çok örnekli bir sınıfı sık tahmin etmek accuracy'yi yükseltebilirken macro-F1 diğer türlerdeki zayıf performansı görünür kılar. GridSearchCV parametreleri ortalama macro-F1 ile seçti. Test kümesi CV veya tuning için kullanılmadı.

### 3.3 Grid Search

- kNN için komşu sayıları 3, 5, 11, 25 ve 41. Ağırlıklar uniform veya distance.
- Random Forest için 200 veya 400 ağaç. Derinlik 10, 20 veya sınırsız. Minimum yaprak boyutu 1, 3 veya 5.
- RBF SVM için C değerleri 0,1, 1 ve 10. Gamma değerleri scale veya 0,1. Bu makinede(RTX3050 4GB, i5 12450H, 16GB RAM) SVM araması 21,3 dakika sürdü.

## 4. Değerlendirme

Model seçimi ve tuning tamamlandıktan sonra her seçili model tüm eğitim verisinde yeniden eğitildi ve kilitli test kümesinde bir kez değerlendirildi. Tablo 2, eğitim CV macro-F1 ile final test macro-F1 ve accuracy sonuçlarını karşılaştırır.

**Tablo 2. CV ve final test sonuçları.**

| Model           | CV macro-F1 | Test macro-F1 | Test accuracy |
| --------------- | ----------: | ------------: | ------------: |
| DummyClassifier |       0,053 |         0,053 |         0,190 |
| kNN             |       0,513 |         0,501 |         0,506 |
| Random Forest   |       0,559 |         0,553 |         0,563 |
| RBF SVM         |       0,532 |         0,529 |         0,539 |

Test macro-F1 açısından en iyi model, CV'de seçilmiş Random Forest oldu. Her modelde CV ve test macro-F1 değerlerinin yakınlığı bu splitte benzer performansa işaret eder; başka bir veri setinde aynı sonucun çıkacağı bilinemez.

![Random Forest final test confusion matrix](figures/05_final_confusion_matrix.png)
**Şekil 5.** Eğitim CV'sinde seçilen Random Forest'ın test confusion matrix'i (`reports/figures/05_final_confusion_matrix.png`). Satırlar gerçek, sütunlar tahmin edilen türdür. Köşegen doğru tahminleri, köşegen dışı hücreler hataları gösterir.

## 5. Sonuçlar ve karşılaştırma

Random Forest, CV'de 0,559 macro-F1 (standart sapma 0,005) ile öndeydi. En iyi ayarı 400 ağaç, maksimum derinlik 20 ve minimum yaprak boyutu 1 idi. RBF SVM 0,532 (standart sapma 0,006) aldı; C=1 ve gamma=0,1 seçildi. kNN 0,513 (standart sapma 0,008) aldı; 41 komşu ve distance ağırlığı seçildi. DummyClassifier macro-F1 değeri 0,053'tür. Tüm adaylar ve seçilen ayarlar proje dizininde `reports/tables/` altındaki CSV/JSON dosyalarında kayıtlıdır.

Ölçekleme CV'de büyük fark yarattı. kNN macro-F1 değeri ölçekleme olmadan 0,261, ölçeklemeyle 0,513 oldu. RBF SVM için değerler sırasıyla 0,169 ve 0,532. Ölçekleri farklı özellikler, ölçekleme yokken uzaklık hesabına eşit olmayan katkı yapabilir; bu da mesafeye dayalı iki modelde sonucu açıklar.

Tekilleştirme sonrası eğitim sınıf sayıları 3.310 (latin) ile 4.321 (rap) arasında değişti. Buna karşın Random Forest test recall değeri latin için 0,348, rock için 0,725 oldu. Bu nedenle sınıf boyutundaki fark recall değişimini tek başına açıklayamıyor.

**Tablo 3. Eğitim satır sayısı ve tür bazında final test recall.**

| Playlist türü | Eğitim satırı | Test recall |
| ------------- | ------------: | ----------: |
| rap           |          4321 |       0,703 |
| pop           |          4105 |       0,426 |
| edm           |          3901 |       0,693 |
| r&b           |          3603 |       0,454 |
| rock          |          3444 |       0,725 |
| latin         |          3310 |       0,348 |

Confusion matrix'te r&b ve rap iki yönde toplam 304 kez, pop ve rock toplam 264 kez karıştırıldı. Latin sık sık pop tahmin edildi. Bu örtüşmeler ses özelliklerinin türler arasında benzer olmasıyla açıklanabilir.

Şekil 6, kNN doğrulama macro-F1 değerinin komşu sayısı ve ağırlık seçimine göre değişimini gösterir. Random Forest'ta derinlik 20, denenen değerler arasında en iyi ortalamayı verdi; sınırsız derinlik yakındı, derinlik 10 daha düşüktü. SVM'de C=1 en iyi ortalamayı verdi; C'yi 10'a çıkarmak CV sonucunu artırmadı.

![kNN parameter effect](figures/06_knn_parameter_effect.png)
**Şekil 6.** Komşu sayısı ve ağırlık seçimine göre kNN doğrulama macro-F1 (`reports/figures/06_knn_parameter_effect.png`).

![Random Forest feature importance](figures/07_rf_feature_importance.png)
**Şekil 7.** Random Forest için en yüksek özellik önemleri (`reports/figures/07_rf_feature_importance.png`).

Bu Random Forest fit'inde en önemli özellikler speechiness, tempo ve danceability oldu. Özellik önemi, ağaçların bölünmelerde özelliği nasıl kullandığını açıklar; türün nedeni olduğunu kanıtlamaz.

## 6. Tartışma

Denenen modeller arasında Random Forest hem CV'de hem final test split'inde en güçlü sonuçları verdi. Test macro-F1 değeri CV sonucuna yakındı; bu da bu split'te genel performansın benzer olduğunu gösterir. Elde edilen sonuçlar türlerin kusursuz ayrılmadığını da keşfetti. Bu durum playlist etiketlerinin örtüşebilmesi ve yalnızca ses özelliklerinin kullanılması ile açıklanabilir. Sözler, çıkış dönemi ve dinleyici davranışı gibi bağlamlar modelde kullanılmadı.

Ölçekleme kNN ve SVM'yi belirgin biçimde iyileştirdi. Bu iki yöntem özellik uzayındaki uzaklıklara veya sınıf sınırlarına dayanır. Değer aralığı geniş bir özellik daha dar aralığa sahip diğer özellikleri baskılayabilir. StandardScaler ile bu adaletsizlik önlenmeye çalışıldı. Random Forest uzaklık hesabına dayanmadığı için ölçeklemeden etkilenmedi.

Hatalar türlere eşit dağılmadı. Eğitim sınıf sayıları birbirine yakın olmasına rağmen latin recall değeri rock'tan düşük çıktı. Confusion matrix r&b-rap ve pop-rock arasında tekrar eden karışıklıklar gösterdi.

Random Forest speechiness, tempo ve danceability özelliklerini daha önemli kullandı. Tabii bu önem puanları türlerin bu özellikler üzerinden ayrıldığını göstermiyor.

Yanlış sınıflandırılmış 15 şarkı adı, sanatçı, gerçek/tahmin türü ve seçilmiş özelliklerle `reports/tables/oof_misclassified_examples.csv` dosyasında bulunur. Bunlar final test hataları değil, eğitim verisindeki out-of-fold tahmin hatalarıdır.

## 7. Sonuç ve kaynaklar

Bu proje Spotify ses özelliklerinden playlist türü tahminini, data-leakage önleyen bir iş akışıyla inceledi. Parça tekrarları split öncesi kaldırıldı. Eğitim CV'si denenen modeller arasında Random Forest'ı seçti; tek final test değerlendirmesinde macro-F1 benzer düzeydeydi. Ölçekleme kNN ve SVM için önemliydi; confusion matrix ve tür bazında recall ise türlerin tamamen ayrışmadığını gösterdi. Başlıca sınırlamalar playlist kaynaklı gürültülü etiketler, kullanılmayan ses bağlamı ve tek veri setidir.

### Kaynaklar

1. JoeBeachCapital. _30000 Spotify Songs_. Kaggle veri seti. https://www.kaggle.com/datasets/joebeachcapital/30000-spotify-songs
2. scikit-learn. _scikit-learn: Machine learning in Python_. https://scikit-learn.org/stable/
