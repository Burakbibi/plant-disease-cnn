"""Bitki hastalığı tahmin demosu (Gradio).

Yerelde:  python app.py            -> tarayıcıda http://127.0.0.1:7860   (python app.py --share: geçici genel link)
Colab'de: notebooks/demo.ipynb     -> çıkan genel (public) linke tıklayın

Fotoğraf sürükleyip bırakın (veya webcam ile çekin); model en olası 3 sınıfı gösterir.
"""
from __future__ import annotations

import html
import inspect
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
LOW_CONF = 0.5  # en yüksek olasılık bunun altındaysa "emin değil" uyarısı

PLANT_TR = {"Apple": "Elma", "Blueberry": "Yaban mersini", "Cherry": "Kiraz", "Corn": "Mısır", "Grape": "Üzüm",
            "Orange": "Portakal", "Peach": "Şeftali", "Pepper (bell)": "Dolmalık biber", "Potato": "Patates",
            "Raspberry": "Ahududu", "Soybean": "Soya", "Squash": "Kabak", "Strawberry": "Çilek", "Tomato": "Domates"}
PLANT_ICON = {"Apple": "🍎", "Blueberry": "🫐", "Cherry": "🍒", "Corn": "🌽", "Grape": "🍇", "Orange": "🍊",
              "Peach": "🍑", "Pepper (bell)": "🫑", "Potato": "🥔", "Raspberry": "🍓", "Soybean": "🫘",
              "Squash": "🎃", "Strawberry": "🍓", "Tomato": "🍅"}
DISEASE_TR = {
    "Apple scab": "Elma karalekesi", "Black rot": "Siyah çürüklük", "Cedar apple rust": "Sedir-elma pası",
    "healthy": "Sağlıklı", "Powdery mildew": "Külleme", "Cercospora leaf spot Gray leaf spot": "Gri yaprak lekesi",
    "Common rust": "Mısır pası", "Northern Leaf Blight": "Kuzey yaprak yanıklığı",
    "Esca (Black Measles)": "Esca (siyah kızamık)", "Leaf blight (Isariopsis Leaf Spot)": "Yaprak yanıklığı",
    "Haunglongbing (Citrus greening)": "Turunçgil yeşillenmesi (HLB)", "Bacterial spot": "Bakteriyel leke",
    "Early blight": "Erken yanıklık", "Late blight": "Geç yanıklık", "Leaf scorch": "Yaprak yanıklığı",
    "Leaf Mold": "Yaprak küfü", "Septoria leaf spot": "Septoria yaprak lekesi",
    "Spider mites Two-spotted spider mite": "Kırmızı örümcek", "Target Spot": "Hedef leke",
    "Tomato Yellow Leaf Curl Virus": "Sarı yaprak kıvırcıklık virüsü", "Tomato mosaic virus": "Mozaik virüsü",
}


def pretty(c: str) -> str:
    plant, _, dis = c.partition("___")
    plant = plant.replace("_(maize)", "").replace("_(including_sour)", "").replace(",_bell", " (bell)")
    return f"{plant.replace('_', ' ')}: {dis.replace('_', ' ').strip()}"


def split_tr(c: str) -> tuple[str, str, str, bool]:
    """Sınıf adı -> (simge, Türkçe bitki, Türkçe durum, sağlıklı mı)."""
    plant, dis = pretty(c).split(": ", 1)
    return PLANT_ICON.get(plant, "🌿"), PLANT_TR.get(plant, plant), DISEASE_TR.get(dis, dis), dis == "healthy"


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


@torch.no_grad()
def _top(img, k=3):
    model, classes = get_model()
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    x = np.asarray(img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BICUBIC), dtype=np.float32)
    p = torch.softmax(model(torch.from_numpy(x / 255.0).permute(2, 0, 1)[None]), 1)[0]
    top = torch.topk(p, k)
    return [(classes[i], float(v)) for v, i in zip(top.values.tolist(), top.indices.tolist())]


EMPTY = """<div class="pd-empty"><div class="pd-empty-icon">🍃</div>
<div>Soldan bir yaprak fotoğrafı yükleyin<br>ya da aşağıdaki örneklerden birini seçin.</div></div>"""


def render(img) -> str:
    """Tahmin sonucunu kart olarak HTML'e çevirir."""
    if img is None:
        return EMPTY
    top = _top(img)
    (c0, p0) = top[0]
    icon, plant, dis, healthy = split_tr(c0)
    status = ("pd-ok", "Sağlıklı görünüyor") if healthy else ("pd-bad", "Hastalık belirtisi")
    warn = ""
    if p0 < LOW_CONF:
        warn = ('<div class="pd-warn">⚠️ Model bu fotoğraftan <b>emin değil</b> (%{:.0f}). Yaprağa daha yakından, '
                'sade bir arka planla ve iyi ışıkta yeniden çekmeyi deneyin.</div>').format(100 * p0)
    rows = []
    for c, p in top:
        ic, pl, ds, _ = split_tr(c)
        rows.append(f"""<div class="pd-row"><div class="pd-row-top"><span>{ic} {html.escape(pl)} · {html.escape(ds)}</span>
<span class="pd-pct">%{100 * p:.1f}</span></div><div class="pd-bar"><div style="width:{max(2, 100 * p):.1f}%"></div></div></div>""")
    return f"""<div class="pd-result">
<div class="pd-head"><div class="pd-icon">{icon}</div><div>
<div class="pd-plant">{html.escape(plant)}</div>
<div class="pd-disease">{html.escape(dis)}</div>
<span class="pd-chip {status[0]}">{status[1]}</span><span class="pd-chip pd-neutral">güven %{100 * p0:.1f}</span>
</div></div>{warn}
<div class="pd-sub">En olası 3 tahmin</div>{''.join(rows)}
<div class="pd-en">Model sınıfı: <code>{html.escape(pretty(c0))}</code></div></div>"""


CSS = """
.gradio-container {max-width: 1080px !important; margin: auto;}
#pd-hero {background: linear-gradient(135deg, #14532d 0%, #166534 45%, #15803d 100%); color: #f0fdf4;
  border-radius: 18px; padding: 28px 32px; margin-bottom: 8px; box-shadow: 0 10px 30px -12px rgba(20,83,45,.55);}
#pd-hero h1 {margin: 0 0 6px 0; font-size: 30px; font-weight: 750; color: #fff; letter-spacing: -.5px;}
#pd-hero p {margin: 0; opacity: .95; font-size: 15.5px; line-height: 1.55; color: #ecfdf5 !important;}
#pd-hero b {color: #fff !important;}
.pd-stats {display: flex; gap: 12px; margin-top: 18px; flex-wrap: wrap;}
.pd-stat {background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.18); border-radius: 12px;
  padding: 10px 14px; min-width: 150px;}
.pd-stat b {display: block; font-size: 22px; color: #fff !important;}
.pd-stat span {font-size: 12.5px; color: #d1fae5 !important;}
.pd-card {border-radius: 16px !important; box-shadow: 0 4px 18px -8px rgba(0,0,0,.18) !important;}
.pd-empty {display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;
  min-height: 330px; color: #6b7280; font-size: 15px; line-height: 1.6; gap: 10px;}
.pd-empty-icon {font-size: 54px; opacity: .8;}
.pd-result {padding: 6px 4px;}
.pd-head {display: flex; gap: 16px; align-items: center; margin-bottom: 14px;}
.pd-icon {font-size: 46px; width: 74px; height: 74px; display: flex; align-items: center; justify-content: center;
  background: #f0fdf4; border-radius: 18px; border: 1px solid #dcfce7;}
.pd-plant {font-size: 14px; text-transform: uppercase; letter-spacing: 1.2px; color: #15803d; font-weight: 700;}
.pd-disease {font-size: 25px; font-weight: 750; color: #111827; margin: 2px 0 8px 0; line-height: 1.2;}
.pd-chip {display: inline-block; font-size: 12.5px; font-weight: 600; padding: 3px 10px; border-radius: 999px;
  margin-right: 6px;}
.pd-ok {background: #dcfce7; color: #166534;} .pd-bad {background: #fee2e2; color: #991b1b;}
.pd-neutral {background: #f3f4f6; color: #374151;}
.pd-warn {background: #fffbeb; border: 1px solid #fde68a; color: #92400e; border-radius: 12px; padding: 10px 12px;
  font-size: 14px; margin: 6px 0 12px 0;}
.pd-sub {font-size: 12.5px; text-transform: uppercase; letter-spacing: 1px; color: #6b7280; margin: 14px 0 8px 0;
  font-weight: 600;}
.pd-row {margin-bottom: 11px;}
.pd-row-top {display: flex; justify-content: space-between; font-size: 14.5px; color: #1f2937; margin-bottom: 5px;}
.pd-pct {font-variant-numeric: tabular-nums; font-weight: 650;}
.pd-bar {height: 9px; background: #f3f4f6; border-radius: 999px; overflow: hidden;}
.pd-bar div {height: 100%; background: linear-gradient(90deg, #22c55e, #15803d); border-radius: 999px;}
.pd-en {margin-top: 14px; font-size: 12px; color: #9ca3af;}
.pd-plants {display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 2px 0;}
.pd-plants span {background: #f0fdf4; border: 1px solid #dcfce7; color: #166534; border-radius: 999px;
  padding: 4px 11px; font-size: 13.5px;}
#pd-foot {text-align: center; color: #6b7280; font-size: 13px; margin-top: 6px;}
@media (prefers-color-scheme: dark) {
  .dark .pd-disease {color: #f9fafb;} .dark .pd-row-top {color: #e5e7eb;}
  .dark .pd-icon, .dark .pd-plants span {background: #052e16; border-color: #14532d;}
  .dark .pd-bar {background: #374151;} .dark .pd-neutral {background: #374151; color: #e5e7eb;}
}
"""


def _theme():
    import gradio as gr
    return gr.themes.Soft(primary_hue="green", secondary_hue="emerald", neutral_hue="gray",
                          radius_size="lg", font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "sans-serif"])


def build_demo():
    import gradio as gr
    card_path = ROOT / "models" / "model_card.json"
    card = json.loads(card_path.read_text()) if card_path.exists() else {}
    examples = sorted(str(p) for p in (ROOT / "samples").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    _, classes = get_model()
    plants = sorted({pretty(c).split(":")[0] for c in classes}, key=lambda p: PLANT_TR.get(p, p))
    chips = "".join(f"<span>{PLANT_ICON.get(p, '🌿')} {PLANT_TR.get(p, p)}</span>" for p in plants)
    stats = ""
    if card:
        stats = f"""<div class="pd-stats">
<div class="pd-stat"><b>38</b><span>sınıf · 14 bitki türü</span></div>
<div class="pd-stat"><b>%{100 * card['pv_test']['accuracy']:.1f}</b><span>laboratuvar fotoğrafları</span></div>
<div class="pd-stat"><b>%{100 * card['pd_test']['accuracy']:.1f}</b><span>gerçek ortam fotoğrafları</span></div>
</div>"""

    kw = {} if "theme" not in inspect.signature(gr.Blocks.__init__).parameters else {"theme": _theme(), "css": CSS}
    with gr.Blocks(title="Yaprak Doktoru · Bitki Hastalığı Teşhisi", **kw) as demo:
        gr.HTML(f"""<div id="pd-hero"><h1>🌿 Yaprak Doktoru</h1>
<p>Bir yaprak fotoğrafından bitki türünü ve hastalığı tahmin eden, <b>sıfırdan eğitilmiş</b> bir evrişimli
sinir ağı (CNN). Fotoğrafı sürükleyip bırakın, kameranızla çekin ya da örneklerden birini seçin.</p>{stats}</div>""")
        with gr.Row(equal_height=True):
            with gr.Column(scale=5):
                inp = gr.Image(type="pil", sources=["upload", "webcam", "clipboard"], label="Yaprak fotoğrafı",
                               height=360, elem_classes="pd-card")
                with gr.Row():
                    clear = gr.Button("Temizle", variant="secondary")
                    btn = gr.Button("Teşhis et", variant="primary")
            with gr.Column(scale=5):
                out = gr.HTML(EMPTY, elem_classes="pd-card", padding=True) \
                    if "padding" in inspect.signature(gr.HTML.__init__).parameters else gr.HTML(EMPTY)
        btn.click(render, inp, out)
        inp.change(render, inp, out)
        clear.click(lambda: (None, EMPTY), None, [inp, out])
        if examples:
            gr.Examples(examples, inp, label="Örnek test fotoğrafları (eğitimde kullanılmadı) – tıklayın",
                        examples_per_page=8)
        with gr.Accordion("Hangi bitkileri tanıyor?", open=False):
            gr.HTML(f'<div class="pd-plants">{chips}</div>')
        with gr.Accordion("Nasıl daha iyi sonuç alırım? · Sınırlamalar", open=False):
            gr.Markdown(
                "- **En iyi sonuç:** tek yaprak, yakın çekim, sade arka plan, iyi ışık.\n"
                "- Model **laboratuvar fotoğraflarında** çok başarılıdır; **tarla/bahçe fotoğraflarında** doğruluk "
                "daha düşüktür (yaklaşık 10 fotoğraftan 6'sı doğru, belirsizlik aralığıyla %50-64).\n"
                "- Yalnızca listedeki 14 bitkinin 38 durumunu tanır. Başka bir bitki veya yaprak dışı bir fotoğraf "
                "verilirse yine de bu sınıflardan birini seçer.\n"
                "- Güven %50'nin altındaysa sonuç uyarıyla gösterilir. Ancak yüksek güven, doğruluğun garantisi "
                "değildir: model alakasız bir görüntüye (ör. rastgele gürültü) bile yüksek güvenle cevap verebilir.\n"
                "- Bu bir eğitim projesidir; gerçek tarımsal teşhis için bir uzmana danışın.")
        gr.HTML('<div id="pd-foot">PlantVillage (CC BY-SA 3.0) ve PlantDoc (CC BY 4.0) verileriyle eğitildi · '
                '<a href="https://github.com/Burakbibi/plant-disease-cnn" target="_blank">GitHub</a></div>')
    return demo


def launch_demo(share: bool = False, **kw):
    """Gradio 4/5 (tema Blocks'ta) ve 6+ (tema launch'ta) sürümleriyle uyumlu başlatma."""
    import gradio as gr
    demo = build_demo()
    if "theme" in inspect.signature(gr.Blocks.launch).parameters:
        kw.update(theme=_theme(), css=CSS)
    return demo.launch(share=share, **kw)


if __name__ == "__main__":
    launch_demo(share="--share" in sys.argv)
