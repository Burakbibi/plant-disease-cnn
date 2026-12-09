"""Bitki hastalığı tahmin demosu (Gradio).

Yerelde:  python app.py            -> tarayıcıda http://127.0.0.1:7860
Colab'de: notebooks/demo.ipynb     -> çıkan genel (public) linke tıklayın

Fotoğraf sürükleyip bırakın (veya webcam ile çekin); model en olası 3 sınıfı gösterir.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.model import load_model  # noqa: E402

MODEL_PATH = ROOT / "models" / "plant_cnn.pt"
IMG_SIZE = 128


def pretty(c: str) -> str:
    plant, _, dis = c.partition("___")
    plant = plant.replace("_(maize)", "").replace("_(including_sour)", "").replace(",_bell", " (bell)")
    return f"{plant.replace('_', ' ')}: {dis.replace('_', ' ').strip()}"


_model, _classes = None, None


def get_model():
    global _model, _classes
    if _model is None:
        _model, _classes, _ = load_model(MODEL_PATH, map_location="cpu")
    return _model, _classes


@torch.no_grad()
def predict(img: Image.Image | np.ndarray | None, k: int = 3) -> dict[str, float]:
    """PIL görüntüsü -> {sınıf adı: olasılık} (en olası k sınıf). Eğitimdeki ön işlemenin aynısı uygulanır:
    RGB'ye çevir, 128x128 bicubic yeniden boyutlandır, [0,1] ölçekle (standardizasyon modelin içinde)."""
    if img is None:
        return {}
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    model, classes = get_model()
    x = np.asarray(img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC), dtype=np.float32)
    x = torch.from_numpy(x / 255.0).permute(2, 0, 1)[None]
    p = torch.softmax(model(x), 1)[0]
    top = torch.topk(p, k)
    return {pretty(classes[i]): float(v) for v, i in zip(top.values.tolist(), top.indices.tolist())}


def build_demo():
    import gradio as gr
    card = json.loads((ROOT / "models" / "model_card.json").read_text()) if (ROOT / "models" / "model_card.json").exists() else {}
    examples = sorted(str(p) for p in (ROOT / "samples").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    _, classes = get_model()
    plants = sorted({pretty(c).split(":")[0] for c in classes})
    info = (f"**Model:** {card.get('label', 'PlantCNN')} – sıfırdan eğitilmiş CNN. "
            + (f"PlantVillage test doğruluğu %{100 * card['pv_test']['accuracy']:.1f}, "
               f"PlantDoc (gerçek ortam) test doğruluğu %{100 * card['pd_test']['accuracy']:.1f}. " if card else ""))
    with gr.Blocks(title="Bitki Hastalığı Sınıflandırma") as demo:
        gr.Markdown("# 🌿 Bitki Hastalığı Sınıflandırma\n"
                    "Bir **yaprak fotoğrafı** yükleyin (sürükle-bırak) veya webcam ile çekin. "
                    "Model en olası 3 sınıfı ve olasılıklarını gösterir.\n\n" + info)
        with gr.Row():
            inp = gr.Image(type="pil", sources=["upload", "webcam", "clipboard"], label="Yaprak fotoğrafı")
            out = gr.Label(num_top_classes=3, label="Tahmin")
        btn = gr.Button("Tahmin et", variant="primary")
        btn.click(predict, inp, out)
        inp.change(predict, inp, out)
        if examples:
            gr.Examples(examples, inp, label="Örnek görüntüler (tıklayın)")
        gr.Markdown(
            "**Sınırlamalar:** Model yalnızca 14 bitki türüne ait 38 sınıfı tanır ("
            + ", ".join(plants) + "). Listede olmayan bir bitki veya yaprak dışı bir fotoğraf verilirse yine de bu "
            "38 sınıftan birini tahmin eder. Sade arka planlı, tek yaprak içeren fotoğraflarda en iyi sonucu verir; "
            "karmaşık arka planlı tarla fotoğraflarında doğruluk belirgin şekilde düşer (bkz. rapor). "
            "Bu bir eğitim projesidir, gerçek tarımsal teşhis için uzman görüşü gerekir.")
    return demo


if __name__ == "__main__":
    share = "--share" in sys.argv
    build_demo().launch(share=share)
