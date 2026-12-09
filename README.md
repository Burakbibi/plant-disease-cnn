# 🌿 Bitki Hastalığı Sınıflandırma – Sıfırdan Eğitilmiş CNN

[![Demo – Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Burakbibi/plant-disease-cnn/blob/main/notebooks/demo.ipynb) **← Modeli denemek için (GPU gerekmez)**

[![Proje notebook'u – Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Burakbibi/plant-disease-cnn/blob/main/notebooks/plant_disease.ipynb) **← Tüm analiz ve eğitim hattı**

Bir yaprak fotoğrafından bitki türünü ve hastalığını (14 bitki, **38 sınıf**) tahmin eden evrişimli sinir ağı (CNN).
Model **sıfırdan** eğitilmiştir: önceden eğitilmiş (ImageNet vb.) ağırlık kullanılmamıştır.
Laboratuvar fotoğraflarıyla (PlantVillage) eğitilen modelin **gerçek ortam** fotoğraflarında (PlantDoc) ne kadar başarılı olduğu da ölçülmüştür.

## Sonuçlar

| Model | PlantVillage test (lab) Accuracy / F1 | PlantDoc test (gerçek ortam) Accuracy / F1 |
|---|---|---|
| Temel CNN (BatchNorm/Dropout/augmentation yok) | 0,977 / 0,969 | 0,099 / 0,093 |
| Geliştirilmiş CNN (+ BatchNorm, Dropout, veri artırma) | **0,982 / 0,977** | 0,153 / 0,144 |
| **Geliştirilmiş CNN + PlantDoc eğitim verisi** (demodaki model) | 0,981 / 0,975 | **0,455 / 0,444** |

F1 = macro F1. PlantVillage testi 10.651 görüntü (38 sınıf), PlantDoc testi 222 görüntü (27 sınıf).
Laboratuvar fotoğraflarında %98 doğruluk gerçek ortama taşınmıyor; az sayıda gerçek fotoğrafı eğitime eklemek PlantDoc doğruluğunu ~3 katına çıkarıyor.
Ayrıntılar: [rapor (PDF)](report/rapor.pdf) · grafikler `outputs/figures/` · tüm metrikler `outputs/results/metrics.json`.

<p align="center"><img src="outputs/figures/fig_gradcam_pd.png" width="850"><br><em>Grad-CAM: modelin gerçek ortam fotoğraflarında nereye baktığı (üst: yalnız laboratuvar verisi, alt: + PlantDoc).</em></p>

## Demo: modeli kendiniz deneyin

1. Yukarıdaki **Demo – Open In Colab** rozetine tıklayın.
2. Colab'de **Çalışma zamanı → Tümünü çalıştır** (Runtime → Run all). Google hesabıyla giriş gerekir, GPU gerekmez.
3. Açılan arayüze bir yaprak fotoğrafı sürükleyin, webcam ile çekin ya da örneklerden birine tıklayın. Model en olası 3 sınıfı gösterir.

Yerelde: `pip install -r requirements.txt` → `python app.py` → tarayıcıda `http://127.0.0.1:7860`.

> Model yalnızca 38 sınıfı tanır. Listede olmayan bir bitki veya yaprak dışı bir fotoğraf verilirse yine de bu sınıflardan birini seçer.
> Sade arka planlı tek yaprak fotoğraflarında güçlüdür; karmaşık arka planlı tarla fotoğraflarında doğruluk belirgin şekilde düşer (aşağıya bakın).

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
  run_experiments.py üç deney: temel CNN, geliştirilmiş CNN, + PlantDoc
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
python -m src.prepare                    # indirme (~3,2 GB) + kalite kontrolü + önbellek
python -m src.eda                        # veri keşfi görselleri
python -m src.run_experiments            # üç modelin eğitimi ve değerlendirmesi
```

Hızlı deneme (her sınıftan 40 görüntü, 2 epoch; asıl sonuçların üzerine yazmaz):

```bash
export PLANT_CACHE_DIR=data/cache_smoke PLANT_OUT_DIR=outputs_smoke
python -m src.prepare --subset 40 && python -m src.eda && python -m src.run_experiments --epochs 2 --smoke
```

## Veri ve atıflar

- **PlantVillage**: Hughes, D. P. & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060. Mohanty, S. P., Hughes, D. P. & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science 7:1419. Lisans: CC BY-SA 3.0. Kaynak: <https://github.com/spMohanty/PlantVillage-Dataset> (yaprak gruplu resmi bölme, Hugging Face `mohanty/PlantVillage`).
- **PlantDoc**: Singh, D. vd. (2020). *PlantDoc: A Dataset for Visual Plant Disease Detection.* CoDS-COMAD 2020. Lisans: CC BY 4.0. Kaynak: <https://github.com/pratikkayal/PlantDoc-Dataset>.
  PlantDoc görüntüleri internetten toplanmıştır ve bir kısmı üçüncü kişilere ait filigran/telif işaretleri taşır; bu depoda yeniden dağıtılmaz. Grafiklerdeki küçük PlantDoc görselleri yalnızca hata analizi amacıyla gösterilmiştir, hakları sahiplerine aittir.

Bu bir eğitim projesidir; gerçek tarımsal teşhis için uzman görüşü gerekir.
