"""Gerçek ortama benzetme verisi (E3 deneyi).

1) PlantVillage yaprak maskeleri: veri setinin 'segmented' (arka planı silinmiş) sürümünden her eğitim
   görüntüsü için 128x128 yumuşak maske çıkarılır. Eğitimde yaprak, rastgele bir gerçek arka plan
   parçasının üzerine yapıştırılır (kompozit).
2) PlantDoc kutu etiketleri (PlantDoc nesne tespiti sürümü): yalnızca BİZİM PlantDoc eğitim kümemizle
   eşleşen görüntülerden (a) yaprak kırpıntıları ek eğitim örneği olarak, (b) kutu dışındaki bölgeler
   arka plan parçası olarak alınır. Doğrulama/test görüntüleriyle eşleşen hiçbir dosya kullanılmaz.

Çalıştırma: python -m src.synth
"""
from __future__ import annotations

import io
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config as C

S = C.IMG_SIZE
SEG_ZIP = C.RAW_DIR / "pv_data.zip"
PD_DET_DIR = C.RAW_DIR / "plantdoc_det"
MASKS = C.CACHE_DIR / "pv_masks.npy"
CROPS = C.CACHE_DIR / "pd_crops.npy"
CROPS_CSV = C.CACHE_DIR / "pd_crops.csv"
BGS = C.CACHE_DIR / "pd_backgrounds.npy"

_zip = None
_segnames = None


# --------------------------------------------------------------------------- 1) yaprak maskeleri
def _seg_key(rel: str) -> tuple[str, str]:
    """(sınıf, '___' sonrası dosya adı kökü): bazı renkli dosyaların adında UUID öneki yok."""
    cls, fn = rel.split("/", 1)
    stem = os.path.splitext(fn)[0].replace("_final_masked", "")
    return cls, stem.split("___")[-1].lower()


def _init_seg(names):
    global _zip, _segnames
    _zip = zipfile.ZipFile(SEG_ZIP)
    _segnames = names


def _mask_one(args):
    i, seg_member = args
    from scipy import ndimage
    if seg_member is None:
        return i, None
    seg = np.asarray(Image.open(io.BytesIO(_zip.read(seg_member))).convert("RGB"))
    m = seg.max(2) > 25
    m = ndimage.binary_opening(m, iterations=2)
    lab, k = ndimage.label(m)
    if k == 0:
        return i, None
    m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    m = ndimage.binary_fill_holes(m)
    if m.mean() < 0.05:  # maske başarısız: kompozit yapılmaz
        return i, None
    mi = Image.fromarray((m * 255).astype(np.uint8)).resize((S, S), Image.Resampling.BILINEAR)
    return i, np.asarray(mi, dtype=np.uint8)


def build_masks(workers: int = 8) -> dict:
    clean = pd.read_csv(C.CACHE_DIR / "index_clean.csv", dtype={"pd_class": str})
    n_cache = int(pd.read_csv(C.CACHE_DIR / "index_full.csv", usecols=["cache_idx"]).cache_idx.max()) + 1
    pv = clean[(clean.source == "pv") & (clean.split == "train")]
    with zipfile.ZipFile(SEG_ZIP) as z:
        seg = [x for x in z.namelist() if x.startswith("raw/segmented/") and x.endswith(".jpg")]
    exact = {x[len("raw/segmented/"):]: x for x in seg}
    by_key: dict = {}
    for x in seg:
        by_key.setdefault(_seg_key(x[len("raw/segmented/"):]), []).append(x)
    jobs = []
    for p, ci in zip(pv.path, pv.cache_idx):
        rel = p.split("raw/color/")[1]
        cand = exact.get(os.path.splitext(rel)[0] + "_final_masked.jpg")
        if cand is None:
            lst = by_key.get(_seg_key(rel), [])
            cand = lst[0] if len(lst) == 1 else None  # belirsiz eşleşmede maske yok
        jobs.append((int(ci), cand))
    masks = np.lib.format.open_memmap(MASKS, mode="w+", dtype=np.uint8, shape=(n_cache, S, S))
    ok = 0
    with Pool(workers, initializer=_init_seg, initargs=(None,)) as pool:
        for i, m in pool.imap_unordered(_mask_one, jobs, chunksize=64):
            if m is not None:
                masks[i] = m
                ok += 1
    masks.flush()
    info = dict(pv_train=len(jobs), mask_ok=ok, mask_rate=ok / len(jobs))
    print("maskeler:", info)
    return info


# --------------------------------------------------------------------------- 2) PlantDoc kutuları
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _parse_boxes(xml_path: Path):
    r = ET.parse(xml_path).getroot()
    out = []
    for o in r.findall("object"):
        b = o.find("bndbox")
        try:
            x1, y1, x2, y2 = (int(float(b.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except Exception:
            continue
        out.append((o.find("name").text.strip(), x1, y1, x2, y2))
    return out


def _det_job(jpg: str):
    import imagehash
    p = Path(jpg)
    try:
        with Image.open(p) as im:
            im.load()
            rgb = im.convert("RGB")
        xmlp = p.with_suffix(".xml")
        boxes = _parse_boxes(xmlp) if xmlp.exists() else []
        return dict(path=jpg, phash=str(imagehash.phash(rgb)), w=rgb.width, h=rgb.height, boxes=boxes)
    except Exception as e:
        return dict(path=jpg, error=str(e)[:100])


def _square(x1, y1, x2, y2, W, H, pad=0.08):
    """Kutuyu kenar payıyla kare yap, görüntü sınırına sığdır."""
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    s = min(s, W, H)
    l = min(max(cx - s / 2, 0), W - s)
    t = min(max(cy - s / 2, 0), H - s)
    return int(l), int(t), int(l + s), int(t + s)


def build_pd_boxes(workers: int = 8, min_box: int = 48, match_thresh: int = 6, leak_thresh: int = 10,
                   bg_per_image: int = 3, seed: int = 42) -> dict:
    from .data import _hamming_matrix
    rng = np.random.default_rng(seed)
    clean = pd.read_csv(C.CACHE_DIR / "index_clean.csv", dtype={"pd_class": str})
    full = pd.read_csv(C.CACHE_DIR / "index_full.csv", dtype={"pd_class": str})
    classes = json.loads((C.CACHE_DIR / "classes.json").read_text())
    cidx = {c: i for i, c in enumerate(classes)}
    pdc = clean[clean.source == "pd"]
    train = pdc[pdc.split == "train"]
    # sızıntı kontrolü için: doğrulama + test + temizlikte çıkarılan TÜM PlantDoc görüntüleri (tam indeks)
    pd_all = full[(full.source == "pd") & full.ok.astype(bool)]
    not_train = pd_all[~pd_all.path.isin(train.path)]

    jpgs = sorted(str(p) for p in PD_DET_DIR.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    with Pool(workers) as pool:
        det = [d for d in pool.imap(_det_job, jpgs, chunksize=16) if "error" not in d]
    dh = [d["phash"] for d in det]
    d_train = _hamming_matrix(dh, train.phash.tolist())
    d_other = _hamming_matrix(dh, not_train.phash.tolist())
    min_train, arg_train = d_train.min(1), d_train.argmin(1)
    min_other = d_other.min(1)

    # tespit sınıf adı -> PV sınıfı: sınıflandırma klasör adı ile aynı adlandırma (PD_TO_PV anahtarları)
    pd2pv = {_norm(k): v for k, v in C.PD_TO_PV.items()}
    stats = dict(det_images=len(det), matched_train=0, rejected_leak=0, unmatched=0,
                 crops=0, crops_label_mismatch=0, crops_unknown_label=0, crops_small=0, bgs=0)
    crops, rows, bgs = [], [], []
    for k, d in enumerate(det):
        if min_other[k] <= leak_thresh:  # val/test/çıkarılmış bir görüntüye benziyor -> hiç kullanma
            stats["rejected_leak"] += 1
            continue
        if min_train[k] > match_thresh:
            stats["unmatched"] += 1
            continue
        stats["matched_train"] += 1
        img_label = train.iloc[arg_train[k]].label_name
        im = Image.open(d["path"]).convert("RGB")
        W, H = im.size
        occ = np.zeros((H, W), bool)
        for name, x1, y1, x2, y2 in d["boxes"]:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            occ[y1:y2, x1:x2] = True
            lab = pd2pv.get(_norm(name))
            if lab is None:
                stats["crops_unknown_label"] += 1
                continue
            if lab != img_label:  # kutu etiketi, sınıflandırma klasörüyle çelişiyor -> güvenme
                stats["crops_label_mismatch"] += 1
                continue
            if min(x2 - x1, y2 - y1) < min_box:
                stats["crops_small"] += 1
                continue
            box = _square(x1, y1, x2, y2, W, H)
            crops.append(np.asarray(im.crop(box).resize((S, S), Image.Resampling.BICUBIC), dtype=np.uint8))
            rows.append(dict(det_path=d["path"], train_path=train.iloc[arg_train[k]].path, label_name=lab,
                             label=cidx[lab], box=list(box)))
        # arka plan: kutularla en fazla %5 örtüşen kare parçalar
        side_min = int(0.25 * min(W, H))
        got = 0
        for _ in range(40):
            if got >= bg_per_image or side_min < 32:
                break
            s = int(rng.uniform(side_min, 0.6 * min(W, H)))
            x, y = int(rng.integers(0, W - s + 1)), int(rng.integers(0, H - s + 1))
            if occ[y:y + s, x:x + s].mean() <= 0.05:
                bgs.append(np.asarray(im.crop((x, y, x + s, y + s)).resize((S, S), Image.Resampling.BICUBIC),
                                      dtype=np.uint8))
                got += 1
    stats["crops"], stats["bgs"] = len(crops), len(bgs)
    np.save(CROPS, np.stack(crops) if crops else np.zeros((0, S, S, 3), np.uint8))
    np.save(BGS, np.stack(bgs) if bgs else np.zeros((0, S, S, 3), np.uint8))
    pd.DataFrame(rows).to_csv(CROPS_CSV, index=False)
    print("PlantDoc kutuları:", stats)
    return stats


def ensure_synth(allow_build: bool = True, workers: int = 8) -> bool:
    """E3 için gereken dosyalar var mı? Yoksa (izin verilmişse) girdileri indirip üretir."""
    if MASKS.exists() and CROPS.exists() and BGS.exists() and CROPS_CSV.exists():
        return True
    if not allow_build:
        return False
    download_inputs()
    main(workers)
    return True


def download_inputs():
    """PlantVillage zip'i (segmented klasörü için) ve PlantDoc nesne tespiti sürümü yoksa indirilir."""
    import subprocess
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not SEG_ZIP.exists():
        print("PlantVillage zip indiriliyor (segmented görüntüler için, ~2 GB)...")
        subprocess.run(["curl", "-L", "-C", "-", "-o", str(SEG_ZIP), f"{C.PV_HF_BASE}/data.zip"], check=True)
    if not PD_DET_DIR.exists():
        print("PlantDoc nesne tespiti sürümü indiriliyor (~1 GB)...")
        zpath = C.RAW_DIR / "plantdoc_det.zip"
        subprocess.run(["curl", "-L", "-o", str(zpath), C.PD_DET_ZIP], check=True)
        with zipfile.ZipFile(zpath) as z:
            top = z.namelist()[0].split("/")[0]
            z.extractall(C.RAW_DIR)
        (C.RAW_DIR / top).rename(PD_DET_DIR)
        zpath.unlink()


def main(workers: int = 8):
    info = {"masks": build_masks(workers), "pd_boxes": build_pd_boxes(workers)}
    (C.RES_DIR / "synth_report.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
