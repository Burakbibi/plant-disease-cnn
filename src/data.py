"""Veri indirme, indeksleme, kalite kontrolü, önbellek ve PyTorch Dataset.

Akış (prepare.py bunu çalıştırır):
  1. PlantVillage (Hugging Face) ve PlantDoc (GitHub) indirilir.
  2. Her görüntü için bir satırlık indeks tablosu kurulur (kaynak, bölme, sınıf, yaprak grubu).
  3. Tek geçişte: dosya açılabiliyor mu, boyut, renk modu, MD5, pHash, ortalama renk,
     128x128 yeniden boyutlandırılmış kopya (uint8 önbellek).
  4. Bozuk/çok küçük dosyalar ve train-test arası kopyalar (sızıntı) ayıklanır.
  5. Doğrulama kümesi ayrılır (PlantVillage'de yaprak gruplu).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import zipfile
from multiprocessing import Pool
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from . import config as C

MIN_SIDE = 32  # bundan küçük kenarlı görüntü "aykırı" sayılır ve çıkarılır


# --------------------------------------------------------------------------- indirme
def download_data(verbose: bool = True) -> None:
    """PlantVillage (yalnızca renkli) ve PlantDoc'u indirir. Varsa atlar."""
    C.ensure_dirs()
    for name in ("color_train.txt", "color_test.txt"):
        p = C.RAW_DIR / name
        if not p.exists():
            urlretrieve(f"{C.PV_HF_BASE}/splits/{name}", p)
    lm = C.RAW_DIR / "leaf-map.json"
    if not lm.exists():
        urlretrieve(f"{C.PV_HF_BASE}/leaf_grouping/leaf-map.json", lm)

    color_dir = C.PV_DIR / "raw" / "color"
    if not color_dir.exists():
        zpath = C.RAW_DIR / "pv_data.zip"
        if not zpath.exists():
            if verbose:
                print("PlantVillage indiriliyor (~2.2 GB)...")
            subprocess.run(["curl", "-L", "-C", "-", "-o", str(zpath), f"{C.PV_HF_BASE}/data.zip"], check=True)
        if verbose:
            print("Renkli görüntüler çıkarılıyor...")
        with zipfile.ZipFile(zpath) as z:
            members = [m for m in z.namelist() if m.startswith("raw/color/")]
            z.extractall(C.PV_DIR, members=members)

    if not (C.PD_DIR / "train").exists():
        if verbose:
            print("PlantDoc indiriliyor (~1 GB)...")
        zpath = C.RAW_DIR / "plantdoc.zip"
        if not zpath.exists():
            subprocess.run(["curl", "-L", "-o", str(zpath), C.PD_ZIP], check=True)
        with zipfile.ZipFile(zpath) as z:
            top = z.namelist()[0].split("/")[0]  # 'PlantDoc-Dataset-master'
            z.extractall(C.RAW_DIR)
        (C.RAW_DIR / top).rename(C.PD_DIR)
        zpath.unlink()


# --------------------------------------------------------------------------- indeks
def pv_classes() -> list[str]:
    return sorted(p.name for p in (C.PV_DIR / "raw" / "color").iterdir() if p.is_dir())


def _leaf_key(filename: str) -> str:
    """'uuid___RUTG._HL 3733.JPG' -> 'rutg._hl 3733' (leaf-map.json anahtarı)."""
    stem = os.path.splitext(filename)[0]
    return stem.split("___")[-1].strip().lower()


def build_pv_index() -> pd.DataFrame:
    leaf_map = json.loads((C.RAW_DIR / "leaf-map.json").read_text())
    rows = []
    for split in ("train", "test"):
        for line in (C.RAW_DIR / f"color_{split}.txt").read_text().splitlines():
            rel = line.strip()
            if not rel:
                continue
            cls = rel.split("/")[2]
            key = _leaf_key(rel.split("/")[-1])
            group = None
            for entry in leaf_map.get(key, []):
                c, leaf_id = entry.split(":::")
                if c == cls:
                    group = f"{cls}:::{leaf_id}"
                    break
            if group is None:
                # leaf-map.json bazı fotoğraf serilerini (~%25) içermiyor. Haritadaki verilerde aynı yaprağın
                # fotoğrafları aynı öneki ve ardışık numaraları taşıyor (%95'inde numara aralığı <= 12).
                # Bu yüzden aynı sınıf+önek içinde 25'lik numara bloklarını tek "yaklaşık yaprak" grubu sayarız:
                # gerçek yaprakları bölmez, en fazla birkaç yaprağı birleştirir (doğrulama bölmesi için ihtiyatlı).
                m = re.match(r"^(.*?)[\s._]*(\d+)$", key)
                group = f"{cls}:::~{m.group(1)}:::{int(m.group(2)) // 25}" if m else f"{cls}:::~{key}"
                from_map = False
            else:
                from_map = True
            rows.append(dict(path=str(C.PV_DIR / rel), source="pv", split=split,
                             label_name=cls, group=group, group_from_map=from_map, base=_base_name(rel)))
    return pd.DataFrame(rows)


def build_pd_index() -> pd.DataFrame:
    rows = []
    for split in ("train", "test"):
        for cls_dir in sorted((C.PD_DIR / split).iterdir()):
            if not cls_dir.is_dir():
                continue
            for f in sorted(cls_dir.iterdir()):
                if f.is_file():
                    rows.append(dict(path=str(f), source="pd", split=split, pd_class=cls_dir.name,
                                     label_name=C.PD_TO_PV[cls_dir.name], group=f"pd:{f.name}",
                                     group_from_map=False, base=f"pd:{f.name}"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- tek geçiş işleme
def _process(path: str):
    import imagehash  # işçi süreçte içe aktar
    try:
        raw = Path(path).read_bytes()
        md5 = hashlib.md5(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            mode, (w, h) = im.mode, im.size
            rgb = im.convert("RGB")
        ph = str(imagehash.phash(rgb))
        arr = np.asarray(rgb.resize((C.IMG_SIZE, C.IMG_SIZE), Image.Resampling.BICUBIC), dtype=np.uint8)
        m = arr.reshape(-1, 3).mean(0)
        return dict(ok=True, width=w, height=h, mode=mode, md5=md5, phash=ph,
                    mean_r=m[0], mean_g=m[1], mean_b=m[2], nbytes=len(raw)), arr
    except Exception as e:  # bozuk / görüntü olmayan dosya
        return dict(ok=False, error=f"{type(e).__name__}: {e}"[:200]), None


def process_and_cache(df: pd.DataFrame, cache_path: Path, workers: int | None = None) -> pd.DataFrame:
    """Tüm görüntüleri bir kez okur, meta bilgileri df'ye ekler, 128x128 kopyaları .npy'a yazar."""
    from tqdm.auto import tqdm
    n = len(df)
    arr = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.uint8, shape=(n, C.IMG_SIZE, C.IMG_SIZE, 3))
    metas = []
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with Pool(workers) as pool:
        for i, (meta, img) in enumerate(tqdm(pool.imap(_process, df["path"].tolist(), chunksize=64),
                                             total=n, desc="Görüntüler işleniyor")):
            metas.append(meta)
            if img is not None:
                arr[i] = img
    arr.flush()
    del arr
    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(metas)], axis=1)
    out["cache_idx"] = np.arange(n)
    return out


# --------------------------------------------------------------------------- temizlik + bölme
def _flat(series: pd.Series) -> dict:
    """groupby().size() sonucunu JSON'a uygun {'pv/test': n} sözlüğüne çevirir."""
    return {("/".join(map(str, k)) if isinstance(k, tuple) else str(k)): int(v) for k, v in series.items()}


def _base_name(path: str) -> str:
    """'uuid___RS_NLB 4044 copy 2.jpg' ve 'uuid___GH_HL Leaf 285.1.JPG' -> 'rs_nlb 4044' / 'gh_hl leaf 285'."""
    s = os.path.splitext(os.path.basename(path))[0].split("___")[-1].lower()
    s = re.sub(r"(\s*copy(\s*\d+)?)+$", "", s)
    s = re.sub(r"\.\d+$", "", s)
    return s.strip()


def _connected_groups(*keys: np.ndarray) -> np.ndarray:
    """Herhangi bir anahtarı paylaşan satırları aynı bileşene koyar (union-find). Bileşen no döndürür."""
    n = len(keys[0])
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k in keys:
        first = {}
        for i, v in enumerate(k):
            if v in first:
                a, b = find(i), find(first[v])
                if a != b:
                    parent[a] = b
            else:
                first[v] = i
    return np.array([find(i) for i in range(n)])


def _hashes(h: list[str]) -> np.ndarray:
    return np.array([int(x, 16) for x in h], dtype=np.uint64)


def _hamming_matrix(a: list[str], b: list[str]) -> np.ndarray:
    """64 bitlik pHash'ler arası Hamming uzaklığı matrisi."""
    return np.bitwise_count(_hashes(a)[:, None] ^ _hashes(b)[None, :])


def _min_hamming(a: list[str], b: list[str], chunk: int = 512) -> np.ndarray:
    """a'daki her hash için b'deki en yakın hash'e uzaklık (büyük kümeler için parça parça)."""
    A, B = _hashes(a), _hashes(b)
    out = np.empty(len(A), dtype=np.uint8)
    for i in range(0, len(A), chunk):
        out[i:i + chunk] = np.bitwise_count(A[i:i + chunk, None] ^ B[None, :]).min(1)
    return out


def clean_and_split(df: pd.DataFrame, pd_near_dup_thresh: int = 4, val_frac_pv: float = 0.1,
                    val_frac_pd: float = 0.15) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Bozuk/aykırı/kopya görüntüleri ayıklar, doğrulama kümesini ayırır. (tüm df, temiz df, rapor) döndürür."""
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split
    rep: dict = {}
    df = df.copy()
    df["drop_reason"] = ""

    # 1) Eksik değer karşılığı: açılamayan / bozuk dosyalar
    bad = ~df["ok"].fillna(False).astype(bool)
    df.loc[bad, "drop_reason"] = "bozuk_dosya"
    rep["bozuk_dosya"] = _flat(df[bad].groupby("source").size())

    # 2) Aykırı değer: çok küçük görüntü
    small = df["ok"].fillna(False).astype(bool) & (df[["width", "height"]].min(axis=1) < MIN_SIDE)
    df.loc[small & (df.drop_reason == ""), "drop_reason"] = "cok_kucuk"
    rep["cok_kucuk"] = _flat(df[small].groupby("source").size())

    # 3) Çelişkili etiket: aynı dosya (MD5) iki farklı sınıfta -> etiket gürültüsü, TÜM kopyalar çıkarılır
    okm = df["ok"].fillna(False).astype(bool)
    n_lab = df[okm].groupby(["source", "md5"])["label_name"].transform("nunique")
    conflict = pd.Series(False, index=df.index)
    conflict.loc[n_lab.index] = n_lab > 1
    df.loc[conflict & (df.drop_reason == ""), "drop_reason"] = "celiskili_etiket"
    rep["celiskili_etiket"] = _flat(df[conflict].groupby(["source", "split"]).size())

    live = df.drop_reason == ""
    # 3b) Birebir kopyalar (MD5). İlki kalır; train'de de olan test kopyası çıkar (test temiz kalsın).
    order = {"train": 0, "test": 1}
    d = df[live].assign(_o=df["split"].map(order)).sort_values(["source", "_o", "cache_idx"])
    dup = d.duplicated(subset=["source", "md5"], keep="first")
    df.loc[d.index[dup], "drop_reason"] = "birebir_kopya"
    rep["birebir_kopya"] = _flat(d[dup].groupby(["source", "split"]).size())

    # 4) PlantDoc yakın kopyaları (pHash Hamming <= eşik): test↔train sızıntısı ve train içi tekrarlar
    live = df.drop_reason == ""
    pdtr = df[live & (df.source == "pd") & (df.split == "train")]
    pdte = df[live & (df.source == "pd") & (df.split == "test")]
    if len(pdtr) and len(pdte):
        hm = _hamming_matrix(pdte.phash.tolist(), pdtr.phash.tolist())
        leak = hm.min(1) <= pd_near_dup_thresh
        df.loc[pdte.index[leak], "drop_reason"] = "test_train_yakin_kopya"
        rep["pd_test_train_yakin_kopya"] = int(leak.sum())
        hm2 = _hamming_matrix(pdtr.phash.tolist(), pdtr.phash.tolist())
        np.fill_diagonal(hm2, 99)
        hm2 = np.triu(hm2 <= pd_near_dup_thresh, 1)  # yalnızca sonraki tekrarı işaretle
        rep_in = hm2.any(0)
        df.loc[pdtr.index[rep_in], "drop_reason"] = "train_ici_yakin_kopya"
        rep["pd_train_ici_yakin_kopya"] = int(rep_in.sum())

    # 5) PlantVillage resmi test bölmesindeki sızıntılar. Resmi bölme yaprak gruplu olsa da bazı dosyalar
    #    'x copy.JPG', 'x.1.JPG' gibi yeniden kaydedilmiş kopyalar ve leaf-map'te çapraz eşlenmiş gruplar içeriyor.
    #    Test görüntüsü şu durumlardan birinde çıkarılır (aynı sınıf içinde):
    #      a) leaf-map'e göre yaprağı eğitimde de var
    #      b) eğitimde aynı taban adlı dosya var ve pHash uzaklığı <= 10 (aynı fotoğrafın varyasyonu)
    #      c) en yakın eğitim görüntüsüne pHash uzaklığı <= 2 (neredeyse aynı görüntü)
    live = df.drop_reason == ""
    pv = df[live & (df.source == "pv")]
    pvte, pvtr_ = pv[pv.split == "test"], pv[pv.split == "train"]
    if len(pvte) and len(pvtr_):
        dmin = _min_hamming(pvte.phash.tolist(), pvtr_.phash.tolist())
        rep["pv_test_train_phash_uzaklik"] = {"0": int((dmin == 0).sum()), "<=2": int((dmin <= 2).sum()),
                                              "<=4": int((dmin <= 4).sum()), "n_test": int(len(dmin))}
        tr_groups = set(pvtr_[pvtr_.group_from_map].group)
        a = pvte.group_from_map & pvte.group.isin(tr_groups)
        tr_base = pvtr_.groupby(["label_name", "base"]).phash.apply(_hashes).to_dict()
        b = np.zeros(len(pvte), dtype=bool)
        c = np.zeros(len(pvte), dtype=bool)
        for k, r in enumerate(pvte.itertuples()):
            h = _hashes([r.phash])[0]
            hs = tr_base.get((r.label_name, r.base))
            if hs is not None and np.bitwise_count(hs ^ h).min() <= 10:
                b[k] = True
            if dmin[k] <= 2:
                same = pvtr_.label_name.to_numpy() == r.label_name
                c[k] = np.bitwise_count(_hashes(pvtr_.phash[same].tolist()) ^ h).min() <= 2
        leak = a.to_numpy() | b | c
        df.loc[pvte.index[leak], "drop_reason"] = "test_train_sizinti"
        rep["pv_test_sizinti_cikarilan"] = {"a_leafmap_grup": int(a.sum()), "b_ayni_ad_phash<=10": int(b.sum()),
                                            "c_phash<=2": int(c.sum()), "toplam_birlesim": int(leak.sum())}

    clean = df[df.drop_reason == ""].copy()
    clean.loc[:, "split"] = clean["split"].astype(str)

    # 6) Doğrulama kümesi
    # Doğrulama grupları: aynı yaprak grubu VEYA aynı sınıf+taban dosya adı (x / x copy / x.1) birbirine bağlanır
    pvtr = clean[(clean.source == "pv") & (clean.split == "train")]
    comp = _connected_groups(pvtr.group.to_numpy(), (pvtr.label_name + "|" + pvtr.base).to_numpy())
    sgkf = StratifiedGroupKFold(n_splits=round(1 / val_frac_pv), shuffle=True, random_state=C.SEED)
    _, val_idx = next(sgkf.split(pvtr, pvtr.label_name, groups=comp))
    clean.loc[pvtr.index[val_idx], "split"] = "val"
    pdtr = clean[(clean.source == "pd") & (clean.split == "train")]
    counts = pdtr.label_name.value_counts()
    strat = pdtr.label_name.where(pdtr.label_name.map(counts) >= 2, "_az")
    try:
        _, val_i = train_test_split(np.arange(len(pdtr)), test_size=val_frac_pd, stratify=strat,
                                    random_state=C.SEED)
    except ValueError:  # çok küçük alt kümelerde (smoke test) katmanlama mümkün olmayabilir
        _, val_i = train_test_split(np.arange(len(pdtr)), test_size=val_frac_pd, random_state=C.SEED)
    clean.loc[pdtr.index[val_i], "split"] = "val"

    # Grup sızıntısı kontrolü (aynı yaprak iki kümede olmamalı)
    pvc = clean[clean.source == "pv"]
    g = {s: set(pvc[pvc.split == s].group) for s in ("train", "val", "test")}
    gm = {s: set(pvc[(pvc.split == s) & pvc.group_from_map].group) for s in ("train", "val", "test")}
    nb = {s: set(pvc[pvc.split == s].label_name + "|" + pvc[pvc.split == s].base) for s in ("train", "val")}
    rep["pv_grup_kesisim"] = {
        "train_val yaprak grubu (0 olmalı)": len(g["train"] & g["val"]),
        "train_val ayni_ad (0 olmalı)": len(nb["train"] & nb["val"]),
        "train_test kesin yaprak kimliği (0 olmalı)": len(gm["train"] & gm["test"]),
        "val_test kesin yaprak kimliği (0 olmalı)": len(gm["val"] & gm["test"]),
    }
    rep["pv_leafmap_eslesme_orani"] = float(df[df.source == "pv"].group_from_map.mean())
    rep["son_dagilim"] = _flat(clean.groupby(["source", "split"]).size())
    rep["cikarilan_toplam"] = int((df.drop_reason != "").sum())
    return df, clean, rep


def load_prepared():
    """prepare.py çıktısını yükler: (temiz indeks, tüm indeks, sınıf listesi, önbellek dizisi)."""
    full = pd.read_csv(C.CACHE_DIR / "index_full.csv", dtype={"pd_class": str})
    clean = pd.read_csv(C.CACHE_DIR / "index_clean.csv", dtype={"pd_class": str})
    classes = json.loads((C.CACHE_DIR / "classes.json").read_text())
    images = np.load(C.CACHE_DIR / "images.npy", mmap_mode="r")
    return clean, full, classes, images


# --------------------------------------------------------------------------- Dataset
def train_transform():
    from torchvision.transforms import v2
    return v2.Compose([
        v2.RandomResizedCrop(C.IMG_SIZE, scale=(0.75, 1.0), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(20),
        v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
    ])


class CachedImages(Dataset):
    """Önbellekteki uint8 görüntülerden (H,W,3) örnek döndürür: (uint8 CHW tensör, etiket)."""

    def __init__(self, cache_path, cache_idx, labels, transform=None):
        self.cache_path = str(cache_path)
        self.cache_idx = np.asarray(cache_idx)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform
        self._arr = None

    def __len__(self):
        return len(self.cache_idx)

    def __getitem__(self, i):
        if self._arr is None:  # her işçi süreç kendi memmap'ini açar
            self._arr = np.load(self.cache_path, mmap_mode="r")
        x = torch.from_numpy(np.array(self._arr[self.cache_idx[i]], copy=True)).permute(2, 0, 1)
        if self.transform is not None:
            x = self.transform(x)
        return x, self.labels[i]
