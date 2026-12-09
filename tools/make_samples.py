"""Demo için samples/ klasörüne test kümelerinden (eğitimde KULLANILMAYAN) örnek görüntüler kopyalar.

PlantVillage: CC BY-SA 3.0, PlantDoc: CC BY 4.0. Atıflar samples/KAYNAK.md dosyasına yazılır.
Kullanım: python tools/make_samples.py
"""
import shutil
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

# Yalnızca PlantVillage: PlantDoc görüntüleri internetten toplanmış, birçoğunda stok fotoğraf filigranı ve
# üçüncü kişilere ait telif işareti var; bu yüzden depoda yeniden dağıtılmaz.
PICK = {
    "pv": ["Tomato___Late_blight", "Apple___Apple_scab", "Corn_(maize)___Common_rust_", "Grape___Black_rot",
           "Potato___Early_blight", "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Tomato___healthy"],
}


def main():
    clean = pd.read_csv(C.CACHE_DIR / "index_clean.csv", dtype={"pd_class": str})
    out = ROOT / "samples"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    lines = ["# Örnek görüntülerin kaynağı\n",
             "Tüm örnekler test kümelerinden seçilmiştir; model eğitiminde kullanılmamıştır. "
             "Görüntüler 512 pikselin üzerindeyse küçültülmüştür.\n",
             "Kaynak: PlantVillage, Hughes & Salathé (2015), Mohanty vd. (2016). Lisans: CC BY-SA 3.0. "
             "https://github.com/spMohanty/PlantVillage-Dataset\n",
             "PlantDoc örneği bilerek konmamıştır: o veri setindeki görüntüler internetten toplanmış olup birçoğunda "
             "üçüncü kişilere ait filigran/telif işareti bulunur. Gerçek ortam denemesi için kendi fotoğrafınızı kullanın.\n",
             "| Dosya | Gerçek sınıf | Orijinal dosya |", "|---|---|---|"]
    for src, classes in PICK.items():
        test = clean[(clean.source == src) & (clean.split == "test")]
        for c in classes:
            cand = test[test.label_name == c].sort_values("path")
            if cand.empty:
                print("bulunamadı:", src, c)
                continue
            row = cand.iloc[len(cand) // 2]
            short = c.split("___")[0].split("_")[0].lower() + "_" + c.split("___")[1].strip("_").lower()
            name = f"{src}_{short}.jpg".replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")
            im = Image.open(row.path).convert("RGB")
            im.thumbnail((512, 512))
            im.save(out / name, quality=92)
            lines.append(f"| {name} | {c} | {Path(row.path).name} |")
    (out / "KAYNAK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
