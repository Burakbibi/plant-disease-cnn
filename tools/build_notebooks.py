"""notebooks/plant_disease.ipynb ve notebooks/demo.ipynb dosyalarını üretir.

Kullanım: python tools/build_notebooks.py <github_kullanici/depo>
"""
import sys
from pathlib import Path

import nbformat as nbf

REPO = sys.argv[1] if len(sys.argv) > 1 else "Burakbibi/plant-disease-cnn"
ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/main/notebooks"

SETUP = f'''# Ortam: Colab'de depo klonlanır ve eksik paketler kurulur; yerelde proje kökü bulunur.
import os, sys, subprocess
from pathlib import Path
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    if not Path("/content/proje").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/{REPO}.git", "/content/proje"], check=True)
    ROOT = Path("/content/proje")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "imagehash", "gradio"], check=True)
else:
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
print("Proje kökü:", ROOT, "| Colab:", IN_COLAB)'''

# ----------------------------------------------------------------------------- ana notebook
nb = nbf.v4.new_notebook()
nb.cells = [
    md(f"""# Bitki Hastalığı Sınıflandırma – Sıfırdan Eğitilmiş CNN

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB}/plant_disease.ipynb)

Yaprak fotoğrafından bitki türü + hastalık (38 sınıf) tahmini. Model **sıfırdan** eğitilir (önceden eğitilmiş ağırlık yok).
Veri: **PlantVillage** (laboratuvar, ~54 bin görüntü) ve **PlantDoc** (gerçek ortam, ~2,5 bin görüntü).

**Çalıştırma modu** (aşağıdaki hücrede `MODE`):
- `"results"`: Eğitim yapmadan depodaki kayıtlı sonuçları gösterir (varsayılan, saniyeler sürer).
- `"smoke"`: Tüm hattı küçük bir alt kümede uçtan uca çalıştırır (Colab'de ~15 dk, çoğu veri indirme). Kodun çalıştığını doğrulamak içindir; skorlar anlamlı değildir.
- `"full"`: Tam eğitim, dört model (GPU gerekir; RTX 4070 Laptop'ta toplam ~1,5 saat, ek ~1 GB indirme).

Kodun ayrıntıları `src/` klasöründedir; bu notebook adımları sırayla çağırır."""),
    code('MODE = "results"   # "results" | "smoke" | "full"'),
    code(SETUP + '''
SMOKE = MODE == "smoke"
if SMOKE:  # deneme çıktıları asıl sonuçların üzerine yazılmasın
    os.environ["PLANT_CACHE_DIR"] = str(ROOT / "data" / "cache_smoke")
    os.environ["PLANT_OUT_DIR"] = str(ROOT / "outputs_smoke")
import json, torch, pandas as pd
from IPython.display import Image, display, Markdown
from src import config as C
WORKERS = min(8, os.cpu_count() or 2)
print("PyTorch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "yok (CPU)")
def show(name, width=1000):
    """Grafiği notebook'a küçültülmüş PNG olarak göm (dosya boyutu küçük kalsın; asıl dosya outputs/figures'da)."""
    import io
    from PIL import Image as PILImg
    p = C.FIG_DIR / name
    if not p.exists():
        print("bulunamadı:", p); return
    im = PILImg.open(p).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), PILImg.Resampling.LANCZOS)
    buf = io.BytesIO(); im.save(buf, format="PNG", optimize=True)
    display(Image(data=buf.getvalue()))'''),
    md("""## 1. Problem tanımı
Çiftçilerin yaprak hastalıklarını erken ve uzman olmadan tanıyabilmesi, ilaçlamanın doğru zamanda ve doğru ürünle yapılmasını sağlar.
**Girdi:** tek bir yaprağın renkli fotoğrafı. **Çıktı:** 38 sınıftan biri (14 bitki türü × hastalık/sağlıklı).
Ek soru: laboratuvar fotoğraflarıyla eğitilen model **gerçek ortam** fotoğraflarında ne kadar başarılı?"""),
    md("## 2. Veri: indirme, kalite kontrolü, ön işleme\n`src/prepare.py`: indirme → indeks → tek geçişte okuma/boyut/MD5/pHash/128×128 önbellek → temizlik → bölme."),
    code('''if MODE != "results":
    from src import prepare
    prepare.main(subset=40 if SMOKE else None)
rep = json.loads((C.RES_DIR / "quality_report.json").read_text())
print(json.dumps(rep, ensure_ascii=False, indent=1))'''),
    md("## 3. Veri keşfi (EDA)"),
    code('''if MODE != "results":
    from src import eda
    eda.main()
print(json.dumps(json.loads((C.RES_DIR / "eda_stats.json").read_text()), ensure_ascii=False, indent=1))
for f in ["fig_eda_sinif_dagilimi.png", "fig_eda_ornekler.png", "fig_eda_boyut_renk.png"]:
    show(f)'''),
    md("""**Uygulanan ön işleme adımları** (yönerge 3.4):
| Adım | Uygulama |
|---|---|
| Eksik değer | Tablo verisi yok; açılamayan/bozuk dosyalar tespit edilip çıkarılır |
| Aykırı değer | Kenarı 32 pikselden küçük görüntüler; birebir (MD5) ve yakın (pHash) kopyalar; aynı fotoğrafın iki farklı etiketle geçtiği çelişkili örnekler çıkarılır |
| Sızıntı temizliği | PlantVillage resmi testinden, eğitimdeki bir görüntünün kopyası/varyasyonu olan 51 görüntü çıkarılır (aynı yaprak grubu, aynı dosya adının `copy`/`.1` sürümü veya pHash ≤ 2) |
| Encoding | Renk modu (CMYK, gri, RGBA) → RGB; sınıf adı → 0–37 tam sayı etiket; PlantDoc sınıfları PlantVillage adlarına eşlenir |
| Yeniden boyutlandırma | 128×128 (bicubic) |
| Normalizasyon / scaling | Pikseller /255 → [0,1], ardından PlantVillage eğitim kümesinin kanal ortalaması/std'si ile standardizasyon |
| Veri artırma | Yalnızca eğitimde: rastgele kırpma, yatay/dikey çevirme, ±20° döndürme, parlaklık/kontrast/doygunluk |
| Gerçekçi arka plan (yalnız E3) | PlantVillage yaprakları (arka planı silinmiş sürümden maske) eğitimde %60 olasılıkla gerçek arka plan parçalarına yapıştırılır; arka planlar ve 6.373 yaprak kırpıntısı PlantDoc kutu etiketli sürümünden, yalnızca bizim eğitim kümemizle eşleşen fotoğraflardan alınır (`src/synth.py`) |
| Veri bölme | PlantVillage hazır train/test bölmesi (yaprak gruplu) + train'den yaprak gruplu %10 doğrulama (aynı yaprak ve aynı dosya adının kopyaları aynı tarafta); PlantDoc train'den katmanlı %15 doğrulama |"""),
    md("## 4. Model\nBeş evrişim bloğu (her blokta 2×[Conv3×3 → BatchNorm → ReLU] + MaxPool), global ortalama havuzlama, Dropout'lu iki katmanlı sınıflandırıcı."),
    code('''from src.model import PlantCNN, count_params
m = PlantCNN(num_classes=38)
print(m); print(f"Eğitilebilir parametre: {count_params(m):,}")'''),
    md("## 5. Eğitim\nDört deney: **E0** temel CNN (BatchNorm/Dropout/artırma yok) → **E1** + BatchNorm, Dropout, veri artırma → **E2** + PlantDoc eğitim verisi → **E3 (nihai)** + gerçekçi arka plan ve PlantDoc yaprak kırpıntıları. Nihai model PlantDoc **doğrulama** F1'ine göre seçilir.\n\nAdamW (lr=1e-3, weight decay=1e-4), batch size 128, en fazla 30 epoch, ReduceLROnPlateau, doğrulama kaybında 5 epoch erken durdurma, en iyi ağırlıklar geri yüklenir."),
    code('''if MODE != "results":
    from src import run_experiments
    run_experiments.run(epochs=2 if SMOKE else 30, workers=WORKERS, smoke=SMOKE)
print((C.RES_DIR / "train_log.txt").read_text())
show("fig_egitim_egrileri.png")'''),
    md("## 6. Değerlendirme"),
    code('''summary = pd.read_csv(C.RES_DIR / "summary.csv")
display(summary.style.format({c: "{:.4f}" for c in summary.columns[2:]}))
metrics = json.loads((C.RES_DIR / "metrics.json").read_text())
for n, r in metrics.items():
    if "restricted_to_pd_classes" in r["pd_test"]:
        x = r["pd_test"]["restricted_to_pd_classes"]
        print(f"{n}: PlantDoc'ta yalnızca PlantDoc sınıfları arasından seçim -> acc {x['accuracy']:.4f}, F1 {x['f1_macro']:.4f}")'''),
    md("**Belirsizlik:** test görüntüleri 2.000 kez yeniden örneklenerek (bootstrap) %95 güven aralıkları ve modeller arası eşleştirilmiş farklar hesaplanır (`src/uncertainty.py`). PlantDoc testi yalnızca 222 görüntü olduğu için aralıklar geniştir."),
    code('''if MODE != "results":
    from src import uncertainty
    uncertainty.main()
ci = json.loads((C.RES_DIR / "confidence_intervals.json").read_text())
rows = [{"Model": n, "Küme": s, "Accuracy": f"{v['acc']:.3f} [{v['acc_ci95'][0]:.3f}–{v['acc_ci95'][1]:.3f}]",
         "Macro F1": f"{v['f1_macro']:.3f} [{v['f1_ci95'][0]:.3f}–{v['f1_ci95'][1]:.3f}]"}
        for n, d in ci["models"].items() for s, v in d.items()]
display(pd.DataFrame(rows))
for k, v in ci["paired"].items():
    print(f"{k}: fark acc {100*v['d_acc']:+.1f} puan [{100*v['d_acc_ci95'][0]:+.1f}, {100*v['d_acc_ci95'][1]:+.1f}]")'''),
    code('''final = "E3_gercekci" if "E3_gercekci" in metrics else "E2_plantdoc"
for f in [f"fig_cm_{final}_pv_test.png", "fig_sinif_f1_pv.png",
          "fig_cm_E1_gelistirilmis_pd_test.png", f"fig_cm_{final}_pd_test.png", "fig_sinif_f1_pd.png"]:
    show(f)'''),
    md("## 7. Hata analizi"),
    code('''for n, r in metrics.items():
    for s in ("pv_test", "pd_test"):
        print(f"\\n{n} / {s} – en sık karışan sınıf çiftleri:")
        for c in r[s]["top_confusions"][:5]:
            print(f"   {c['count']:4d}  {c['true']}  ->  {c['pred']}")
for f in [f"fig_hatalar_{final}_pv_test.png", "fig_hatalar_E1_gelistirilmis_pd_test.png",
          f"fig_hatalar_{final}_pd_test.png", "fig_gradcam_pd.png"]:
    show(f)'''),
    md("## 8. Demo modeli ile tek görüntü tahmini\nPaylaşılan model `models/plant_cnn.pt`. Etkileşimli arayüz için `notebooks/demo.ipynb`."),
    code('''from app import predict
from PIL import Image as PILImage
samples = sorted((ROOT / "samples").glob("*.jpg"))
if (ROOT / "models" / "plant_cnn.pt").exists() and samples:
    for p in samples[:4]:
        print(p.name, "->", predict(PILImage.open(p)))
else:
    print("Demo modeli veya örnek görüntü yok (smoke modunda model dışa aktarılmaz).")'''),
]
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
               "language_info": {"name": "python"}, "accelerator": "GPU",
               "colab": {"provenance": [], "gpuType": "T4"}}
(ROOT / "notebooks").mkdir(exist_ok=True)
nbf.write(nb, ROOT / "notebooks" / "plant_disease.ipynb")

# ----------------------------------------------------------------------------- demo notebook
demo = nbf.v4.new_notebook()
demo.cells = [
    md(f"""# 🌿 Bitki Hastalığı Tahmin Demosu

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB}/demo.ipynb)

**Nasıl kullanılır?**
1. Üst menüden **Çalışma zamanı → Tümünü çalıştır** (Runtime → Run all). GPU gerekmez.
2. Son hücrenin altında arayüz açılır (ayrıca `https://….gradio.live` linki verilir).
3. Bir yaprak fotoğrafını sürükleyip bırakın, webcam ile çekin veya hazır örneklerden birine tıklayın.

Model, eğitimde görmediği fotoğraflarla test edilebilir. Yalnızca 14 bitki türüne ait 38 sınıfı tanır."""),
    code(SETUP),
    code('''from app import launch_demo
launch_demo(share=IN_COLAB, debug=False)'''),
]
demo.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                 "language_info": {"name": "python"}, "colab": {"provenance": []}}
nbf.write(demo, ROOT / "notebooks" / "demo.ipynb")
print("yazıldı:", ROOT / "notebooks")
