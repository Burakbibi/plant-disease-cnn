# Yaprak Fotoğrafından Bitki Hastalığı Teşhisi: Sıfırdan Eğitilmiş CNN

CENTER: **Hazırlayan:** Burak · Aralık 2026 · Makine Öğrenmesi ile Probleme Uygun Çözüm Geliştirme

CENTER: **Kod:** [github.com/Burakbibi/plant-disease-cnn](https://github.com/Burakbibi/plant-disease-cnn) · **Colab demo:** [demo.ipynb](https://colab.research.google.com/github/Burakbibi/plant-disease-cnn/blob/main/notebooks/demo.ipynb) · **Colab analiz:** [plant_disease.ipynb](https://colab.research.google.com/github/Burakbibi/plant-disease-cnn/blob/main/notebooks/plant_disease.ipynb)

## 2. Problem Tanımı

Bitki hastalıkları verimi düşürür ve doğru teşhis çoğu zaman uzman gerektirir. Bu projede girdi tek bir **yaprak fotoğrafı**, çıktı ise 14 bitki türü ve hastalık durumunu birlikte belirten **38 sınıftan biri**dir (ör. "Domates: Geç yanıklık", "Elma: Sağlıklı"). Problem bir **çok sınıflı görüntü sınıflandırma** problemidir ve derin öğrenme ile, önceden eğitilmiş ağırlık kullanmadan **sıfırdan eğitilen bir CNN** ile çözülmüştür. Laboratuvar fotoğraflarıyla eğitilen bir modelin **gerçek tarla/internet fotoğraflarında** ne kadar başarılı olduğu da ölçülmüş, bu fark projenin ana bulgusu olmuştur.

## 3. Veri Seti

| | PlantVillage (ana veri) | PlantDoc (gerçek ortam) |
|---|---|---|
| Kaynak | Hughes & Salathé 2015; Mohanty vd. 2016, [GitHub](https://github.com/spMohanty/PlantVillage-Dataset) | Singh vd. 2020, [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset) |
| Lisans | CC BY-SA 3.0 | CC BY 4.0 |
| Görüntü (temizlik sonrası) | 54.233 (38 sınıf, 14 bitki) | 2.501 (28 sınıf) |
| Çekim koşulu | Laboratuvar: tek yaprak, sade arka plan, 256×256 | İnternetten toplanmış tarla fotoğrafları, farklı boyut |
| Eğitim / doğrulama / test | 39.228 / 4.354 / 10.651 | 1.937 / 342 / 222 |

Hedef değişken sınıf etiketidir (klasör adı). Tablo verisi yoktur; "değişkenler" görüntünün pikselleridir. PlantDoc'un 28 sınıfı elle PlantVillage sınıflarına eşlenmiştir (ör. "Bell_pepper leaf spot" → "Pepper (bell): Bacterial spot"), böylece model her iki veride de aynı 38 sınıf üzerinden değerlendirilir. Veride kişisel veya hassas bilgi yoktur.

## 4. Veri Analizi ve Ön İşleme

![Şekil 1. Sınıf dağılımı. PlantVillage'de en büyük sınıf (Portakal: Citrus greening, 5.507) en küçük sınıftan (Patates: Sağlıklı, 152) 36 kat büyüktür; PlantDoc'ta 10 PlantVillage sınıfı hiç yoktur.](../outputs/figures/fig_eda_sinif_dagilimi.png){width=10}

**Yorum (Şekil 1):** Belirgin bir **sınıf dengesizliği** vardır (oran 36,2). Bu yüzden yalnızca accuracy yerine **macro precision/recall/F1** raporlanmıştır; macro ortalamada her sınıf eşit ağırlık taşır. Az örnekli sınıfların recall değeri eğitimden sonra kontrol edilmiş, örnek sayısıyla recall arasında anlamlı ilişki bulunmamıştır (Spearman ρ = 0,06; en küçük sınıf Patates: Sağlıklı'nın recall'u 1,00). Bu nedenle sınıf ağırlıklandırma (class weight) **gerekli görülmemiştir**.

![Şekil 2. Örnek görüntüler: üst satır PlantVillage, alt satır aynı sınıflardan PlantDoc.](../outputs/figures/fig_eda_ornekler.png){width=9.5}

**Yorum (Şekil 2):** PlantVillage görüntüleri tek yaprak ve düz arka plandan oluşur. PlantDoc görüntülerinde ise birden çok yaprak, toprak, el, gölge ve bazılarında **filigran/yazı** bulunur. İki veri arasındaki bu görsel fark (domain shift), Bölüm 7-8'deki performans düşüşünün temel nedenidir.

![Şekil 3. Görüntü boyutları, ortalama parlaklık ve yeşil baskınlığı dağılımları.](../outputs/figures/fig_eda_boyut_renk.png){width=13.5}

**Yorum (Şekil 3):** PlantVillage'in tamamı 256×256 iken PlantDoc boyutları 115-6000 piksel arasında değişir (medyan 800×667). PlantDoc'ta parlaklık daha değişkendir (std 39,1 / 19,5) ve beyaz arka planlı görsellerden kaynaklanan ikinci bir tepe görülür. Yeşil baskınlığı da daha yüksektir (ort. 29,9 / 12,9), çünkü kadrajda yeşil bitki örtüsü vardır. Bu fark, ortak boyuta getirmeyi ve renk/parlaklık artırımını gerekli kılmıştır.

**Uygulanan ön işleme adımları:**

| Adım | Ne yapıldı / neden |
|---|---|
| Eksik / bozuk veri | Tüm dosyalar açılıp kontrol edildi: açılamayan dosya 0, 32 pikselden küçük görüntü 0. |
| Aykırı / hatalı kayıt | MD5 ile birebir kopyalar (24) ve aynı görüntünün farklı sınıflarda geçtiği çelişkili etiketler (18) çıkarıldı. PlantDoc'ta algısal hash (pHash) ile yakın kopyalar (56) temizlendi. |
| Veri sızıntısı | PlantVillage'de aynı yaprağın farklı açılardan birden çok fotoğrafı vardır. Bölme **yaprak bazında** yapıldı (yaprak gruplu resmi bölme + dosya adından yaprak grubu çıkarımı). Testte eğitim kümesiyle aynı yaprağa ait veya pHash ile neredeyse aynı 51 görüntü bulunup çıkarıldı; son durumda train/val/test yaprak kesişimi **0**'dır. |
| Encoding | 38 sınıf adı 0-37 tamsayı etiketlere çevrildi (`models/classes.json`). |
| Renk modu ve boyut | CMYK, gri ve RGBA görüntüler RGB'ye çevrildi; tümü 128×128'e (bicubic) indirildi. 128 piksel, lekeleri korurken eğitimi hızlandıran bir dengedir. |
| Ölçekleme | Pikseller 0-255 → 0-1, ardından kanal bazında standardize edildi (ortalama/std **yalnızca eğitim kümesinden**: [0,468; 0,491; 0,410] / [0,192; 0,168; 0,212]). |
| Veri artırma | **Yalnızca eğitimde**: rastgele kırpma (%75-100), yatay/dikey çevirme, ±20° döndürme, parlaklık/kontrast/doygunluk değişimi. Amaç ezberlemeyi azaltmak ve gerçek fotoğraf koşullarına benzetmektir. |
| Bölme ve denge | PlantVillage: resmi test kümesi + eğitimden yaprak gruplu, sınıf oranını koruyan %10 doğrulama. PlantDoc: resmi test kümesi + eğitimden %15 doğrulama. Sınıf dengesi yukarıda tartışıldı. |

Toplamda 56.883 görüntüden 149'u (%0,26) çıkarılmıştır.

## 5. Model / Yöntem

Görüntüdeki leke, renk değişimi ve doku gibi yerel desenleri öğrenmek için en uygun yöntem **evrişimli sinir ağıdır (CNN)**. Ödev gereği model **sıfırdan** tasarlanıp eğitilmiştir.

**Mimari (PlantCNN, 1,95 milyon parametre):** 5 evrişim bloğu (kanal sayısı 32→64→128→192→256). Her blokta iki adet 3×3 Conv + BatchNorm + **ReLU**, ardından 2×2 MaxPool vardır. Sonrasında Global Average Pooling, Dropout(0,4), 256 nöronlu tam bağlı katman (ReLU), Dropout(0,4) ve 38 çıkışlı katman (**softmax**) gelir. 3×3 filtreler küçük lekeleri yakalar, derin katmanlar yaprak şekli gibi büyük desenleri öğrenir; Global Average Pooling parametre sayısını düşük tutar.

Model geliştirmeyi göstermek için aynı mimarinin üç sürümü karşılaştırılmıştır:

| Model | BatchNorm | Dropout | Veri artırma | Eğitim verisi |
|---|---|---|---|---|
| Temel CNN (E0) | yok | yok | yok | PlantVillage |
| Geliştirilmiş CNN (E1) | var | 0,4 | var | PlantVillage |
| Geliştirilmiş CNN + PlantDoc (E2) | var | 0,4 | var | PlantVillage + PlantDoc eğitim |

## 6. Eğitim / Uygulama Süreci

PyTorch ile RTX 4070 Laptop GPU'da (bf16 karışık hassasiyet) eğitilmiştir. **Kayıp:** çok sınıflı problem için cross-entropy. **Optimizer:** AdamW (lr 1e-3, weight decay 1e-4), hızlı ve kararlı yakınsama sağladığı için seçilmiştir. **Öğrenme oranı:** doğrulama kaybı 2 epoch iyileşmezse 0,3 ile çarpılır (ReduceLROnPlateau). **Batch size:** 128 (8 GB GPU belleğine sığan ve kararlı gradyan veren değer). **Epoch:** en fazla 30, doğrulama kaybı 5 epoch iyileşmezse **erken durdurma**, en iyi epoch'un ağırlıkları geri yüklenir. **Doğrulama:** ayrı tutulan doğrulama kümesi; test kümeleri yalnızca en sonda bir kez kullanılmıştır. E2'de PlantDoc eğitim görüntüleri (1.937) PlantVillage'e (39.228) göre çok az olduğundan her epoch'ta 5 kez tekrarlanmıştır. Tohum (seed) 42 sabittir. Eğitim süreleri 8,4 / 10,5 / 14,5 dakika, en iyi epoch'lar 18 / 19 / 22'dir.

![Şekil 4. Eğitim (kesikli) ve doğrulama (düz) kaybı ile doğruluğu; dikey çizgiler en iyi epoch'u gösterir.](../outputs/figures/fig_egitim_egrileri.png){width=12}

**Yorum (Şekil 4):** Temel CNN'in eğitim kaybı 10⁻⁴'e kadar düşerken doğrulama kaybı 0,13'te kalmış ve yükselmeye başlamıştır. Bu açık bir **aşırı öğrenme (overfitting)** işaretidir. Geliştirilmiş modellerde eğitim ve doğrulama eğrileri birbirine yakın kalmıştır; BatchNorm, Dropout ve veri artırma bu açığı kapatmıştır.

## 7. Değerlendirme Sonuçları

Metrikler: accuracy, macro precision/recall/F1 ve top-3 accuracy (doğru sınıfın ilk 3 tahminde olma oranı). PlantDoc test kümesi 222 görüntü ve 27 sınıf içerir; metrikler bu sınıflar üzerinden hesaplanmıştır.

| Model | Test | Accuracy | Precision | Recall | F1 | Top-3 |
|---|---|---|---|---|---|---|
| Temel CNN | PlantVillage | 0,977 | 0,972 | 0,968 | 0,969 | 0,999 |
| Geliştirilmiş CNN | PlantVillage | **0,982** | 0,975 | **0,980** | **0,977** | 0,999 |
| Geliştirilmiş CNN + PlantDoc | PlantVillage | 0,981 | **0,975** | 0,976 | 0,975 | 0,999 |
| Temel CNN | PlantDoc | 0,099 | 0,178 | 0,108 | 0,093 | 0,230 |
| Geliştirilmiş CNN | PlantDoc | 0,153 | 0,168 | 0,166 | 0,144 | 0,297 |
| Geliştirilmiş CNN + PlantDoc | PlantDoc | **0,455** | **0,486** | **0,454** | **0,444** | **0,716** |

![Şekil 5. Seçilen modelin (E2) PlantVillage test karışıklık matrisi (satır bazında oran = recall).](../outputs/figures/fig_cm_E2_plantdoc_pv_test.png){width=8.6}

**Yorum:** Laboratuvar fotoğraflarında üç model de çok başarılıdır (F1 ≥ 0,969). Geliştirmeler F1'i 0,969'dan 0,977'ye çıkarmış, hata sayısını yaklaşık %22 azaltmıştır (242 → 188 hata). Karışıklık matrisinin köşegeni neredeyse tamamen doludur. Asıl fark **gerçek ortamda** görülür: yalnızca laboratuvar verisiyle eğitilen modeller PlantDoc'ta %10-15 doğrulukta kalır. Eğitime az sayıda gerçek fotoğraf eklemek (E2) doğruluğu **%45,5'e**, top-3 doğruluğunu %71,6'ya çıkarırken laboratuvar başarısını korumuştur (0,981). Gerçek kullanım amacına en uygun olduğu için **E2 nihai model seçilmiş** ve demoda kullanılmıştır.

## 8. Hata Analizi

**Laboratuvar (PlantVillage) hataları:** Hatalar çoğunlukla benzer hastalıklar arasındadır: E2'de yanlış tahminlerin %63,5'inde bitki türü doğru, yalnızca hastalık yanlıştır. En zayıf sınıflar Mısır: Cercospora yaprak lekesi (recall 0,86; %12'si Kuzey yaprak yanıklığı sanılıyor), Domates: Erken yanıklık (0,89) ve Domates: Geç yanıklık (0,93). Domates ve patates geç yanıklığı aynı patojenden (*Phytophthora infestans*) kaynaklanır ve görüntüde gerçekten benzerdir.

**Gerçek ortam (PlantDoc) hataları ve nedenleri:**

- **Alan farkı (domain shift):** E1 modeli PlantDoc'ta görüntülerin yalnızca %30'unda bitki türünü bile doğru bulabilmiştir. Bu modelde 27 sınıfın 13'ünde F1 sıfırdır. Grad-CAM örneklerinde (Şekil 6, üst satır) E1'in dikkati sıklıkla yaprak yerine arka plana, kenarlara veya filigrana kaydığını gösterir. Model laboratuvarın düz arka planını "normal" kabul ettiği için karmaşık sahnede ipucu kaybolur.
- **Gerçek veri eklemenin etkisi:** E2'de bitki türü doğruluğu %63,5'e çıkmış, Grad-CAM dikkati yaprak ve lekelerin üzerine toplanmıştır (Şekil 6, alt satır). En iyi sınıflar Kabak: Külleme (F1 0,91) ve Mısır: Pas (0,89) gibi belirgin görsel işareti olan hastalıklardır.
- **Kalan hatalar:** Sağlıklı yapraklar birbirine karışır (Yaban mersini ve Kiraz → Elma: Sağlıklı, 5 ve 4 örnek), çünkü hastalık işareti yokken türü ayırt etmek zordur. Domates hastalıkları kendi aralarında karışır (Septoria ↔ Bakteriyel leke). Biber: Bakteriyel leke hiç bilinememiştir (F1 0). Test kümesinde sınıf başına 3-12 görüntü olduğundan sınıf bazındaki PlantDoc skorları yüksek belirsizlik taşır.
- **Aşırı güven:** Yalnız laboratuvarla eğitilen E0 modelinin PlantDoc'taki yanlış tahminlerinin %56'sı 0,9'un üzerinde güvenle verilmiştir. E2'de bu oran %7'ye düşmüştür ve yanlış tahminlerde ortalama güven 0,54'tür. Yani düşük güvenli bir tahmin kullanıcıya "emin değilim" olarak gösterilebilir.
- **Kapsam dışı girdi:** Model yalnızca 38 sınıfı bilir. Başka bir bitki veya yaprak dışı bir fotoğraf verildiğinde yine bu sınıflardan birini seçer.

![Şekil 6. PlantDoc test görüntülerinde Grad-CAM: modelin karar verirken baktığı bölgeler (kırmızı = yüksek önem). Üst: yalnız laboratuvar verisiyle eğitilen model (E1), alt: PlantDoc eklenmiş model (E2). G: gerçek, T: tahmin.](../outputs/figures/fig_gradcam_pd.png){width=14}

## 9. Sonuç ve Geliştirme Önerileri

Sıfırdan eğitilen 1,95 milyon parametreli bir CNN, laboratuvar koşullarındaki yaprak fotoğraflarında 38 sınıfta **%98,1 doğruluk ve 0,975 macro F1** elde etmiştir. BatchNorm, Dropout ve veri artırma aşırı öğrenmeyi belirgin biçimde azaltmıştır. Projenin en önemli bulgusu, laboratuvar başarısının gerçek ortama **taşınmadığıdır** (%15 doğruluk). Eğitime yalnızca ~2 bin gerçek fotoğraf eklemek bu skoru üç katına çıkarmıştır (%45,5). Model sade arka planlı fotoğraflarda güvenilir, tarla fotoğraflarında ise yalnızca **yardımcı bir ön tanı** aracıdır; demo arayüzü bu sınırlamayı belirtir.

**Geliştirme önerileri:** (1) Daha fazla ve çeşitli **gerçek ortam fotoğrafı** toplamak: en büyük kazanç buradan gelmiştir. (2) Önce yaprağı bulan bir **nesne tespiti/segmentasyon** adımı ekleyip arka planı kırpmak (PlantDoc'taki kutu etiketleri bunun için kullanılabilir). (3) Arka plan değiştirme, bulanıklaştırma gibi daha güçlü veri artırma ile alan farkını azaltmak. (4) Daha yüksek çözünürlük (224 piksel) ve daha derin, artık bağlantılı (ResNet tipi) bir mimari denemek. (5) Belirli bir güven eşiğinin altındaki tahminlerde "emin değilim" yanıtı ve kapsam dışı girdi tespiti eklemek. (6) Eğitimleri farklı seed'lerle tekrarlayıp sonuçların kararlılığını ölçmek.
