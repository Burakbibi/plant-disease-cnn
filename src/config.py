"""Proje genelindeki yollar ve sabitler."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PV_DIR = RAW_DIR / "pv"                      # pv/raw/color/<sınıf>/<dosya>
PD_DIR = RAW_DIR / "plantdoc"                # plantdoc/{train,test}/<sınıf>/<dosya>
# Smoke test gibi denemeler asıl sonuçların üzerine yazmasın diye ortam değişkeniyle değiştirilebilir
CACHE_DIR = Path(os.environ.get("PLANT_CACHE_DIR", DATA_DIR / "cache"))
OUT_DIR = Path(os.environ.get("PLANT_OUT_DIR", ROOT / "outputs"))
FIG_DIR = OUT_DIR / "figures"
RES_DIR = OUT_DIR / "results"
CKPT_DIR = OUT_DIR / "checkpoints"
MODEL_DIR = ROOT / "models"                  # demo için paylaşılan nihai model

PV_HF_BASE = "https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main"
PD_ZIP = "https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/refs/heads/master"
PD_DET_ZIP = "https://codeload.github.com/pratikkayal/PlantDoc-Object-Detection-Dataset/zip/refs/heads/master"

IMG_SIZE = 128
SEED = 42

# PlantDoc sınıf klasörü -> PlantVillage sınıf adı (28 sınıfın hepsi elle eşlendi).
# Not: PlantDoc "Bell_pepper leaf spot" sınıfını PlantVillage "Bacterial_spot" ile eşledik.
PD_TO_PV = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf": "Tomato___healthy",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
}


def ensure_dirs():
    for d in (RAW_DIR, CACHE_DIR, FIG_DIR, RES_DIR, CKPT_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
