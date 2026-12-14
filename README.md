# 🌿 Bitki Hastalığı Sınıflandırma – Sıfırdan Eğitilmiş CNN

[![Demo – Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Burakbibi/plant-disease-cnn/blob/main/notebooks/demo.ipynb) **← Modeli denemek için (GPU gerekmez)**

[![Proje notebook'u – Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Burakbibi/plant-disease-cnn/blob/main/notebooks/plant_disease.ipynb) **← Tüm analiz ve eğitim hattı**

Bir yaprak fotoğrafından bitki türünü ve hastalığını (14 bitki, **38 sınıf**) tahmin eden evrişimli sinir ağı (CNN).
Model **sıfırdan** eğitilmiştir: önceden eğitilmiş (ImageNet vb.) ağırlık kullanılmamıştır.
Laboratuvar fotoğraflarıyla (PlantVillage) eğitilen modelin **gerçek ortam** fotoğraflarında (PlantDoc) ne kadar başarılı olduğu da ölçülmüştür.

## Sonuçlar

| Model | PlantVillage test (laboratuvar) Accuracy / F1 | PlantDoc test (gerçek ortam) Accuracy / F1 |
|---|---|---|
| E0 Temel CNN (BatchNorm/Dropout/artırma yok) | 0,977 / 0,969 | 0,099 / 0,093 |
| E1 + BatchNorm, Dropout, veri artırma | **0,982 / 0,977** | 0,153 / 0,144 |
| E2 + PlantDoc eğitim verisi | 0,981 / 0,975 | 0,455 / 0,444 |
| **E3 + gerçekçi arka plan ve yaprak kırpıntıları (demodaki model)** | 0,971 / 0,964 | **0,577 / 0,564** |

F1 = macro F1. PlantVillage testi 10.651 görüntü (38 sınıf), PlantDoc testi 222 görüntü (27 sınıf).
%95 bootstrap güven aralıkları: nihai modelin PlantDoc doğruluğu **[0,505 – 0,644]**, PlantVillage doğruluğu [0,968 – 0,974]
(`outputs/results/confidence_intervals.json`). Gerçek ortam doğruluğunu "yaklaşık %50-64" olarak okumak doğrudur.

Laboratuvardaki %98 başarı gerçek ortama taşınmıyor (%15). Az sayıda gerçek fotoğraf eklemek (%45) ve laboratuvar yapraklarını
gerçek arka planlara yerleştirmek (%58) bu farkı büyük ölçüde kapatıyor; bunun bedeli laboratuvarda yaklaşık 1 puanlık kayıp.
Nihai model test kümesine bakılmadan, PlantDoc **doğrulama** F1'ine göre seçildi.
**Ek deney (E4):** Nihai model, hiç görmediği bir kaynaktan (Pakistan domates tarla fotoğrafları) 91 test fotoğrafında yalnızca
%22,0 doğru; yani gerçek ortam başarısı her tarlaya genellenmiyor. O kaynaktan 373 fotoğrafla yeniden eğitilen E4 orada %73,6'ya
çıktı, ancak PlantDoc doğrulamasında anlamlı fark yaratmadı (F1 +2,6 [−2,0; +7,0] puan) ve laboratuvar doğruluğunu düşürdü
(−0,5 [−0,8; −0,2]); bu yüzden demodaki model E3 olarak kaldı (`outputs/results/e4/compare_e3_e4.json`).
Veri setinin 830 özgün fotoğrafından 250'si PlantDoc kopyası çıktığı için ayıklandı (`outputs/results/pk_quality_report.json`).

Ayrıntılar: [rapor (PDF)](report/rapor.pdf) · grafikler `outputs/figures/` · tüm metrikler `outputs/results/metrics.json`.

<p align="center"><img src="outputs/figures/fig_gradcam_pd.png" width="850"><br><em>Grad-CAM: modelin gerçek ortam fotoğraflarında nereye baktığı (üst: yalnız laboratuvar verisi, alt: nihai model).</em></p>

## Demo: modeli kendiniz deneyin

1. Yukarıdaki **Demo – Open In Colab** rozetine tıklayın.
2. Colab'de **Çalışma zamanı → Tümünü çalıştır** (Runtime → Run all). Google hesabıyla giriş gerekir, GPU gerekmez.
3. Açılan arayüze bir yaprak fotoğrafı sürükleyin, webcam ile çekin ya da örneklerden birine tıklayın. Model en olası 3 sınıfı gösterir.

Yerelde: `pip install -r requirements.txt` → `python app.py` → tarayıcıda `http://127.0.0.1:7860`.

> Model yalnızca 38 sınıfı tanır. Listede olmayan bir bitki veya yaprak dışı bir fotoğraf verilirse yine de bu sınıflardan birini seçer.
> Sade arka planlı tek yaprak fotoğraflarında güçlüdür; karmaşık arka planlı tarla fotoğraflarında doğruluk daha düşüktür (~%50-64, yukarıya bakın).

## Proje yapısı

```
src/
  config.py          yollar, sabitler, PlantDoc→PlantVillage sınıf eşlemesi
  data.py            indirme, indeks, kalite kontrolü, sızıntı temizliği, bölme, Dataset
  prepare.py         veri hazırlığı (çalıştırılabilir)
  eda.py             veri keşfi görselleri
  model.py           PlantCNN (sıfırdan, 5 evrişim bloğu)
  train.py           eğitim döngüsü (AdamW, ReduceLROnPlateau, erken durdurma)
  evaluate.py        metrikler, karışıklık matrisi, Grad-CAM
  run_experiments.py dört deney: temel CNN → geliştirilmiş CNN → + PlantDoc → + gerçekçi arka plan
  synth.py           E3 için yaprak maskeleri, PlantDoc yaprak kırpıntıları ve arka plan parçaları
  run_e3.py          E3 eğitim verisi (arka plan kompoziti) ve tek başına E3 eğitimi
  uncertainty.py     bootstrap %95 güven aralıkları
  extra_pk.py        ek deney E4: Pakistan domates verisinin temizliği (kopya/sızıntı kontrolü) ve bölünmesi
  run_e4.py          ek deney E4: E3 + Pakistan fotoğraflarıyla eğitim (demodaki modele dokunmaz)
app.py               Gradio demo arayüzü
notebooks/           plant_disease.ipynb (tüm hat), demo.ipynb (deneme arayüzü)
models/              paylaşılan nihai model (plant_cnn.pt) ve sınıf listesi
outputs/             grafikler (figures/) ve metrikler (results/)
samples/             demo için örnek test görüntüleri
report/              proje raporu (PDF / Word)
```

## Baştan çalıştırma

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # GPU için PyTorch'u pytorch.org'daki komutla kurun
python -m src.prepare                    # indirme (~3 GB) + kalite kontrolü + önbellek
python -m src.eda                        # veri keşfi görselleri
python -m src.synth                      # E3 verisi (PlantDoc kutu etiketli sürüm ~1 GB indirilir)
python -m src.run_experiments            # dört modelin eğitimi ve değerlendirmesi (~1,5 saat, RTX 4070)
python -m src.uncertainty                # güven aralıkları
```

Ek deney E4 (isteğe bağlı): Pakistan veri setinin zip'i Mendeley'de tarayıcı doğrulaması istediği için elle indirilir
(<https://data.mendeley.com/datasets/3mbnb82mxd/2>, `data/raw/pk_dl/pakistan.zip` olarak kaydedin):

```bash
python -m src.extra_pk && python -m src.run_e4 && python -m tools.compare_e4
```

Hızlı deneme (her sınıftan 40 görüntü, 2 epoch; asıl sonuçların üzerine yazmaz):

```bash
export PLANT_CACHE_DIR=data/cache_smoke PLANT_OUT_DIR=outputs_smoke
python -m src.prepare --subset 40 && python -m src.eda && python -m src.run_experiments --epochs 2 --smoke
```

## Veri ve atıflar

- **PlantVillage**: Hughes, D. P. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060. Mohanty, S. P., Hughes, D. P. & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science 7:1419. Lisans: CC BY-SA 3.0. Kaynak: <https://github.com/spMohanty/PlantVillage-Dataset> (yaprak gruplu resmi bölme, Hugging Face `mohanty/PlantVillage`).
- **PlantDoc**: Singh, D. vd. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection.* CoDS-COMAD 2020. Lisans: CC BY 4.0. Kaynak: <https://github.com/pratikkayal/PlantDoc-Dataset> (sınıflandırma) ve <https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset> (kutu etiketleri, E3).
- **Pakistan domates veri seti (yalnızca ek deney E4)**: *Tomato Leaf Disease Classification Dataset in Pakistan*, Mendeley Data, <https://data.mendeley.com/datasets/3mbnb82mxd/2>. Lisans: CC BY 4.0. Yalnızca "Dataset (raw)" klasöründeki özgün fotoğraflar kullanıldı.
  PlantDoc görüntüleri internetten toplanmıştır ve bir kısmı üçüncü kişilere ait filigran/telif işaretleri taşır; bu depoda yeniden dağıtılmaz. Grafiklerdeki küçük PlantDoc görselleri yalnızca hata analizi amacıyla gösterilmiştir, hakları sahiplerine aittir.

Bu bir eğitim projesidir; gerçek tarımsal teşhis için uzman görüşü gerekir.
