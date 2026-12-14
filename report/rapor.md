# Yaprak Fotoğrafından Bitki Hastalığı Teşhisi: Sıfırdan Eğitilmiş CNN

CENTER: **Hazırlayan:** Burak · Aralık 2026 · Makine Öğrenmesi ile Probleme Uygun Çözüm Geliştirme

CENTER: **Kod:** [github.com/Burakbibi/plant-disease-cnn](https://github.com/Burakbibi/plant-disease-cnn) · **Colab demo:** [demo.ipynb](https://colab.research.google.com/github/Burakbibi/plant-disease-cnn/blob/main/notebooks/demo.ipynb) · **Colab analiz:** [plant_disease.ipynb](https://colab.research.google.com/github/Burakbibi/plant-disease-cnn/blob/main/notebooks/plant_disease.ipynb)

## 2. Problem Tanımı

Bitki hastalıkları verimi düşürür ve doğru teşhis çoğu zaman uzman gerektirir. Bu projede girdi tek bir **yaprak fotoğrafı**, çıktı ise 14 bitki türü ve hastalık durumunu birlikte belirten **38 sınıftan biri**dir (ör. "Domates: Geç yanıklık", "Elma: Sağlıklı"). Problem bir **çok sınıflı görüntü sınıflandırma** problemidir ve derin öğrenme ile, önceden eğitilmiş ağırlık kullanmadan **sıfırdan eğitilen bir CNN** ile çözülmüştür. Laboratuvar fotoğraflarıyla eğitilen bir modelin **gerçek tarla/internet fotoğraflarında** ne kadar başarılı olduğu ölçülmüş ve bu fark adım adım kapatılmaya çalışılmıştır; bu, projenin ana bulgusudur.

## 3. Veri Seti

| | PlantVillage (ana veri) | PlantDoc (gerçek ortam) |
|---|---|---|
| Kaynak | Hughes & Salathé 2015; Mohanty vd. 2016, [GitHub](https://github.com/spMohanty/PlantVillage-Dataset) | Singh vd. 2020, [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset) |
| Lisans | CC BY-SA 3.0 | CC BY 4.0 |
| Görüntü (temizlik sonrası) | 54.233 (38 sınıf, 14 bitki) | 2.501 (28 sınıf) |
| Çekim koşulu | Laboratuvar: tek yaprak, sade arka plan, 256×256 | İnternetten toplanmış tarla fotoğrafları, farklı boyut |
| Eğitim / doğrulama / test | 39.228 / 4.354 / 10.651 | 1.937 / 342 / 222 |

Hedef değişken sınıf etiketidir (klasör adı); "değişkenler" görüntünün pikselleridir. PlantDoc'un 28 sınıfı elle PlantVillage sınıflarına eşlenmiştir (ör. "Bell_pepper leaf spot" → "Pepper (bell): Bacterial spot"), böylece iki veri aynı 38 sınıf üzerinden değerlendirilir. Veride kişisel veya hassas bilgi yoktur.

## 4. Veri Analizi ve Ön İşleme

![Şekil 1. Sınıf dağılımı. PlantVillage'de en büyük sınıf (Portakal: Citrus greening, 5.507) en küçük sınıftan (Patates: Sağlıklı, 152) 36 kat büyüktür; PlantDoc'ta 10 PlantVillage sınıfı hiç yoktur.](../outputs/figures/fig_eda_sinif_dagilimi.png){width=9}

**Yorum (Şekil 1):** Belirgin bir **sınıf dengesizliği** vardır (oran 36,2). Bu yüzden yalnızca accuracy yerine **macro precision/recall/F1** raporlanmıştır; macro ortalamada her sınıf eşit ağırlık taşır. Az örnekli sınıfların recall değeri eğitimden sonra kontrol edilmiş, örnek sayısıyla recall arasında anlamlı ilişki bulunmamıştır (nihai modelde Spearman ρ = 0,08; en küçük sınıf Patates: Sağlıklı'nın recall'u 0,94). Bu nedenle sınıf ağırlıklandırma (class weight) **gerekli görülmemiştir**.

![Şekil 2. Örnek görüntüler: üst satır PlantVillage, alt satır aynı sınıflardan PlantDoc.](../outputs/figures/fig_eda_ornekler.png){width=8.5}

**Yorum (Şekil 2):** PlantVillage görüntüleri tek yaprak ve düz arka plandan oluşur. PlantDoc görüntülerinde ise birden çok yaprak, toprak, el, gölge ve bazılarında **filigran/yazı** bulunur. İki veri arasındaki bu görsel fark (domain shift), Bölüm 7-8'deki performans düşüşünün temel nedenidir.

![Şekil 3. Görüntü boyutları, ortalama parlaklık ve yeşil baskınlığı dağılımları.](../outputs/figures/fig_eda_boyut_renk.png){width=12.5}

**Yorum (Şekil 3):** PlantVillage'in tamamı 256×256 iken PlantDoc boyutları 115-6000 piksel arasında değişir (medyan 800×667). PlantDoc'ta parlaklık daha değişkendir (std 39,1 / 19,5; beyaz arka planlı görsellerden ikinci bir tepe) ve yeşil baskınlığı daha yüksektir (29,9 / 12,9; kadrajda bitki örtüsü). Bu fark ortak boyuta getirmeyi ve renk/parlaklık artırımını gerekli kılmıştır.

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
| Arka plan (E3) | PlantVillage'in arka planı silinmiş sürümünden yaprak maskeleri çıkarıldı (%99,96 başarı). Eğitimde görüntülerin %60'ında yaprak, rastgele ölçek ve konumla gerçek bir arka plan parçasına yapıştırıldı. Arka planlar ve 6.373 yaprak kırpıntısı, PlantDoc'un kutu etiketli sürümünden **yalnızca bizim eğitim kümemizle eşleşen** fotoğraflardan alındı; doğrulama/test fotoğraflarına benzeyen 703 görüntü kullanılmadı. |

Toplamda 56.883 görüntüden 149'u (%0,26) çıkarılmıştır.

## 5. Model / Yöntem

Görüntüdeki leke, renk değişimi ve doku gibi yerel desenleri öğrenmek için en uygun yöntem **evrişimli sinir ağıdır (CNN)**. Ödev gereği model **sıfırdan** tasarlanıp eğitilmiştir.

**Mimari (PlantCNN, 1,95 milyon parametre):** 5 evrişim bloğu (kanal sayısı 32→64→128→192→256). Her blokta iki adet 3×3 Conv + BatchNorm + **ReLU**, ardından 2×2 MaxPool vardır. Sonrasında Global Average Pooling, Dropout(0,4), 256 nöronlu tam bağlı katman (ReLU), Dropout(0,4) ve 38 çıkışlı katman (**softmax**) gelir. 3×3 filtreler küçük lekeleri yakalar, derin katmanlar yaprak şekli gibi büyük desenleri öğrenir; Global Average Pooling parametre sayısını düşük tutar.

Aynı mimarinin dört sürümü sırayla eğitilmiştir; her adım bir öncekinin zayıflığına yanıttır:

| Model | BatchNorm | Dropout | Veri artırma | Eğitim verisi |
|---|---|---|---|---|
| Temel CNN (E0) | yok | yok | yok | PlantVillage |
| Geliştirilmiş CNN (E1) | var | 0,4 | var | PlantVillage |
| Geliştirilmiş CNN + PlantDoc (E2) | var | 0,4 | var | PlantVillage + PlantDoc eğitim |
| **Gerçekçi arka planlı CNN (E3, nihai)** | var | 0,4 | var + arka plan kompoziti | E2 + PlantDoc yaprak kırpıntıları |

## 6. Eğitim / Uygulama Süreci

PyTorch ile RTX 4070 Laptop GPU'da (bf16) eğitilmiştir. **Kayıp:** çok sınıflı problem için cross-entropy. **Optimizer:** AdamW (lr 1e-3, weight decay 1e-4), hızlı ve kararlı yakınsama sağladığı için seçilmiştir. **Öğrenme oranı:** doğrulama kaybı 2 epoch iyileşmezse 0,3 ile çarpılır (ReduceLROnPlateau). **Batch size:** 128 (8 GB GPU belleğine sığan ve kararlı gradyan veren değer). **Epoch:** en fazla 30, doğrulama kaybı 5 epoch iyileşmezse **erken durdurma**, en iyi epoch'un ağırlıkları geri yüklenir. **Doğrulama:** ayrı tutulan doğrulama kümesi; test kümeleri yalnızca en sonda bir kez kullanılmıştır. E2 ve E3'te PlantDoc eğitim görüntüleri (1.937) PlantVillage'e (39.228) göre çok az olduğundan her epoch'ta 5 kez, E3'teki yaprak kırpıntıları 3 kez tekrarlanmıştır. Tohum (seed) 42 sabittir. Eğitim süreleri 8,4 / 10,5 / 14,5 / 21,5 dakika, en iyi epoch'lar 18 / 19 / 22 / 24'tür. **Nihai model, test kümesine bakılmadan, PlantDoc doğrulama kümesindeki macro F1'e göre seçilmiştir** (E2: 0,449, E3: 0,514).

![Şekil 4. Eğitim (kesikli) ve doğrulama (düz) kaybı ile doğruluğu; dikey çizgiler en iyi epoch'u gösterir.](../outputs/figures/fig_egitim_egrileri.png){width=11.5}

**Yorum (Şekil 4):** Temel CNN'in eğitim kaybı 10⁻⁴'e kadar düşerken doğrulama kaybı 0,13'te kalmış ve yükselmeye başlamıştır. Bu açık bir **aşırı öğrenme (overfitting)** işaretidir. Geliştirilmiş modellerde eğitim ve doğrulama eğrileri birbirine yakın kalmıştır; BatchNorm, Dropout ve veri artırma bu açığı kapatmıştır. E3'te eğitim doğruluğu (zorlaştırılmış veri nedeniyle) daha yavaş yükselir ve 30 epoch'ta hâlâ artmaktadır.

## 7. Değerlendirme Sonuçları

Metrikler: accuracy, macro precision/recall/F1 ve top-3 accuracy (doğru sınıfın ilk 3 tahminde olma oranı). PlantDoc test kümesi 222 görüntü ve 27 sınıf içerir; metrikler bu sınıflar üzerinden hesaplanmıştır. PV: PlantVillage testi (laboratuvar), PD: PlantDoc testi (gerçek ortam). Köşeli parantezler, test görüntülerinin 2.000 kez yeniden örneklenmesiyle (bootstrap) hesaplanan **%95 güven aralığıdır**.

| Model | Test | Accuracy [%95 GA] | Precision | Recall | F1 [%95 GA] | Top-3 |
|---|---|---|---|---|---|---|
| E0 | PV | 0,977 [0,974–0,980] | 0,972 | 0,968 | 0,969 [0,965–0,974] | 0,999 |
| E1 | PV | **0,982** [0,980–0,985] | 0,975 | **0,980** | **0,977** [0,973–0,980] | 0,999 |
| E2 | PV | 0,981 [0,978–0,984] | **0,975** | 0,976 | 0,975 [0,971–0,979] | 0,999 |
| **E3 (nihai)** | PV | 0,971 [0,968–0,974] | 0,964 | 0,965 | 0,964 [0,959–0,968] | 0,997 |
| E0 | PD | 0,099 [0,063–0,140] | 0,178 | 0,108 | 0,093 [0,054–0,123] | 0,230 |
| E1 | PD | 0,153 [0,108–0,203] | 0,168 | 0,166 | 0,144 [0,102–0,178] | 0,297 |
| E2 | PD | 0,455 [0,387–0,518] | 0,486 | 0,454 | 0,444 [0,368–0,492] | 0,716 |
| **E3 (nihai)** | PD | **0,577** [0,505–0,644] | **0,611** | **0,562** | **0,564** [0,490–0,614] | **0,829** |

![Şekil 5. Nihai modelin (E3) PlantVillage test karışıklık matrisi (satır bazında oran = recall).](../outputs/figures/fig_cm_E3_gercekci_pv_test.png){width=7.8}

**Yorum:** Laboratuvarda tüm modeller çok başarılıdır (F1 ≥ 0,964; 10.651 görüntü sayesinde aralıklar ±0,3 puan). E0→E1 geliştirmeleri hata sayısını %22 azaltmıştır (242 → 188). Asıl fark **gerçek ortamdadır**: yalnız laboratuvar verisiyle eğitilen modeller PD'de %10-15'te kalır; gerçek fotoğraf eklemek (E2) %45,5'e, gerçekçi arka plan ve yaprak kırpıntıları (E3) **%57,7'ye** çıkarır. Aynı test görüntüleri üzerinde eşleştirilmiş bootstrap ile E3−E2 farkı PlantDoc'ta **+12,2 puan [5,4–18,9]**, PlantVillage'de **−1,0 puan [−1,3 ile −0,7]**'dir; yani gerçek ortamdaki kazanç da laboratuvardaki küçük kayıp da istatistiksel olarak gerçektir. **E3 nihai model** olarak demoda kullanılmıştır. PD aralıklarının genişliği (±7 puan) 222 görüntülük testin sınırlı kesinliğini gösterir: gerçek ortam doğruluğunu **"yaklaşık %50-64"** olarak okumak daha doğrudur.

## 8. Hata Analizi

**Laboratuvar (PlantVillage) hataları:** Hatalar çoğunlukla benzer hastalıklar arasındadır: E3'te yanlış tahminlerin %57'sinde bitki türü doğru, yalnızca hastalık yanlıştır. En sık karışmalar Domates → Patates geç yanıklığı (22 örnek; ikisi de aynı patojenden, *Phytophthora infestans*, kaynaklanır), Ahududu → Kiraz sağlıklı (20) ve Domates erken yanıklık → hedef leke (17)'dir. E3'ün laboratuvardaki kaybının bir kısmı sağlıklı yaprak karışmalarındandır (Ahududu: Sağlıklı recall 0,91 → 0,82).

**Gerçek ortam (PlantDoc) hataları ve nedenleri:**

- **Alan farkı (domain shift):** E1 PD'de görüntülerin yalnızca %30'unda bitki türünü bulabilmiş, 27 sınıfın 13'ünde F1 sıfır kalmıştır. Grad-CAM'de (Şekil 6, üst) dikkati sıklıkla arka plana, kenarlara veya filigrana kayar: düz laboratuvar arka planına alışan model karmaşık sahnede ipucunu kaybeder.
- **Çözümün etkisi:** E3'te bitki türü doğruluğu %74'e çıkmış, F1'i sıfır olan sınıf kalmamış, Grad-CAM dikkati yaprak ve lekeler üzerine toplanmıştır (Şekil 6, alt; rastgele 6 örnek, yalnızca gösterim). En iyi sınıflar Üzüm: Siyah çürüklük, Çilek: Sağlıklı ve Kabak: Külleme'dir (F1 0,91-0,93).
- **Kalan hatalar:** Sağlıklı yapraklar birbirine karışır (Kiraz → Yaban mersini, 5 örnek), çünkü hastalık işareti yokken türü ayırt etmek zordur. Bakteriyel leke biber ile domates arasında karışır (4). En zayıf sınıflar Kiraz: Sağlıklı, Patates: Geç yanıklık ve Domates: Bakteriyel leke'dir (F1 0,14-0,18); ancak bu sınıflarda testte yalnızca 5-10 görüntü vardır, sınıf bazında skorlar çok belirsizdir.
- **Başka bir tarlaya genelleme (ek deney E4):** Hiç görülmemiş bir kaynakta (Pakistan domates tarla fotoğrafları, CC BY 4.0) model 91 fotoğrafta yalnızca **%22,0** doğrudur. O kaynaktan 373 fotoğrafla eğitilen E4 orada %73,6'ya çıkmış, fakat PlantDoc doğrulamasında anlamlı fark yaratmamış (F1 +2,6 [−2,0; +7,0]) ve laboratuvarda düşmüştür (−0,5 [−0,8; −0,2]); E3 korunmuştur.
- **Güven ve kapsam dışı girdi:** E3'te güveni ≥0,9 olan tahminler PD'nin %55'ini kapsar ve %78 doğrudur; güveni 0,5'in altındakiler çoğunlukla yanlıştır, bu yüzden demo bu durumda uyarı gösterir. Ancak yanlışların %29'u da 0,9 üzeri güvenle verilmiştir (E2'de %7) ve model rastgele gürültüye bile %96 güvenle bir sınıf atamıştır: yalnız 38 sınıfı bildiği için yaprak dışı fotoğrafta da bunlardan birini seçer. Yüksek güven doğruluğun garantisi değildir.

![Şekil 6. PlantDoc test görüntülerinde Grad-CAM: modelin karar verirken baktığı bölgeler (kırmızı = yüksek önem). Üst: yalnız laboratuvar verisiyle eğitilen model (E1), alt: nihai model (E3). G: gerçek, T: tahmin.](../outputs/figures/fig_gradcam_pd.png){width=12}

## 9. Sonuç ve Geliştirme Önerileri

Sıfırdan eğitilen 1,95 milyon parametreli bir CNN laboratuvar fotoğraflarında %98'e varan doğruluğa ulaşmış, BatchNorm/Dropout/veri artırma aşırı öğrenmeyi azaltmıştır. En önemli bulgu, bu başarının gerçek ortama **taşınmadığıdır** (%15). Az sayıda gerçek fotoğraf eklemek (%45,5) ve laboratuvar yapraklarını gerçek arka planlara yerleştirmek bu farkı önemli ölçüde kapatmıştır: nihai model gerçek ortam fotoğraflarında **%57,7 [50,5–64,4]** doğruluk ve %83 top-3 doğruluğuna ulaşırken laboratuvarda %97,1 doğruluğu korumuştur. Model tarla fotoğraflarında yalnızca **yardımcı bir ön tanı** aracıdır; demo bu sınırlamayı belirtir.

**Geliştirme önerileri:** (1) Daha fazla ve çeşitli **gerçek ortam fotoğrafı**: en büyük kazanç buradan gelmiştir, özellikle modelin kullanılacağı ortamdan (E4). (2) Önce yaprağı bulan bir **nesne tespiti** adımı (PlantDoc kutu etiketleriyle) ve tahmini yalnızca yaprak üzerinde yapmak. (3) 224 piksel çözünürlük ve ResNet tipi mimari. (4) Güven kalibrasyonu ve kapsam dışı girdi tespiti. (5) Farklı seed'lerle tekrar.
