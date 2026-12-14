"""Ek gerçek ortam verisi: Pakistan domates yaprağı veri seti (Mendeley Data, CC BY 4.0; 830 özgün tarla fotoğrafı,\nzip'teki 7.200 görüntünün geri kalanı bu fotoğrafların çoğaltılmış kopyalarıdır ve kullanılmaz).

Kaynak: "Tomato Leaf Disease Classification Dataset in Pakistan", https://data.mendeley.com/datasets/3mbnb82mxd/2
Sınıflar (6): Early Blight, Late Blight, Septoria Leaf Spot, Leaf Mold, Yellow Leaf Curl Virus, Healthy
-> PlantVillage domates sınıflarına eşlenir.

Adımlar: indirme -> indeks -> okuma/MD5/pHash/128x128 önbellek -> temizlik (bozuk, kopya, çelişkili etiket,
PlantVillage kopyası, PlantDoc doğrulama/test'e benzeyen görüntü) -> yakın-kopya grupları bölünmeden
%80 eğitim / %20 test (Pakistan testi = ek, bağımsız gerçek ortam testi).

Çalıştırma: python -m src.extra_pk
"""
from __future__ import annotations

import json
import re
import subprocess
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data import _connected_groups, _hamming_matrix, _process

URL = ("https://data.mendeley.com/public-files/datasets/3mbnb82mxd/files/"
       "4844fda3-b66b-4b2a-bd83-775c0da974ea/file_downloaded")
ZIP = C.RAW_DIR / "pk_dl" / "pakistan.zip"
PK_DIR = C.RAW_DIR / "pakistan"
IMAGES = C.CACHE_DIR / "pk_images.npy"
INDEX = C.CACHE_DIR / "pk_index.csv"

# klasör adı ("tomato" ve "leaf" sözcükleri atılmış, normalize) -> PlantVillage sınıfı
PK_TO_PV = {
    "earlyblight": "Tomato___Early_blight",
    "lateblight": "Tomato___Late_blight",
    "septoriaspot": "Tomato___Septoria_leaf_spot",
    "mold": "Tomato___Leaf_Mold",
    "yellowcurlvirus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "healthy": "Tomato___healthy",
}
# Zip'te "Augmented Dataset" (çevirme/döndürme ile çoğaltılmış 7.200 kopya) ve "Dataset (raw)" (830 özgün
# fotoğraf) var. Yalnızca özgün fotoğraflar kullanılır: çoğaltılmış kopyalar bölmeler arasında sızıntı yaratır
# ve bizim veri artırmamızla aynı işi yapar.
RAW_SUB = "Dataset (raw)"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower()).replace("tomato", "").replace("leaf", "")


PD_HAM, PD_COS = 10, 0.95        # PlantDoc kopyası: döndürmeye duyarsız pHash veya öznitelik kosinüs benzerliği
GROUP_HAM, GROUP_COS = 12, 0.93
# Otomatik eşiklerin kaçırdığı, gözle doğrulanmış sorunlu dosyalar (dosya adı -> neden)
MANUAL_DROP = {
    "SS_ (31).jpg": "plantdoc_kopyasi",                        # PlantDoc doğrulama görüntüsünün kırpılmışı
    "IMG-20240728-WA0069.jpg": "celiskili_yakin_kopya",        # aynı yaprak WA0085 ile farklı etiketli
    "IMG-20240728-WA0085.jpg": "celiskili_yakin_kopya",
}  # Pakistan içi aynı yaprak/fotoğraf grubu (fazla gruplamak zararsız, eksik zararlı)


def _fname_key(p: str) -> str:
    """URL kodlaması, Roboflow ekleri ve uzantılar atılmış küçük harfli dosya adı."""
    from urllib.parse import unquote
    n = unquote(unquote(Path(p).name)).lower()
    n = re.sub(r"_(jpe?g|png)\.rf\.[0-9a-f]+", "", n)
    while True:
        m = re.sub(r"\.(jpe?g|png|webp|gif)$", "", n)
        if m == n:
            return n
        n = m


def _base_key(p: str) -> str:
    """Klasördeki hazır çoğaltma eklerini (_change_90, _mirror_vertical) at."""
    n = _fname_key(p)
    return re.sub(r"_(change_\d+|mirror_\w+)$", "", n)


def _ham(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(a[:, None], b[None, :])
    return np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)


def _d8_signatures(imgs, variants: int = 8):
    """Her görüntünün 8 döndürme/çevirme varyantı için pHash (uint64) ve E3 modelinin
    L2-normalize havuzlanmış öznitelikleri. E3 checkpoint'i yoksa yalnızca pHash kullanılır."""
    import imagehash
    import torch
    from PIL import Image
    from .model import load_model

    def d8(x):
        v = [np.rot90(x, k) for k in range(4)] + [np.rot90(x[:, ::-1], k) for k in range(4)]
        return [np.ascontiguousarray(a) for a in v[:variants]]
    H = np.array([[int(str(imagehash.phash(Image.fromarray(v))), 16) for v in d8(x)] for x in imgs], dtype=np.uint64)
    ck = C.CKPT_DIR / "E3_gercekci.pt"
    if not ck.exists():
        return H, np.zeros((variants, len(imgs), 1), np.float32)
    m, _, _ = load_model(ck)
    m.eval()
    out = []
    with torch.no_grad():
        for k in range(variants):
            e = []
            for i in range(0, len(imgs), 256):
                x = torch.from_numpy(np.stack([d8(a)[k] for a in imgs[i:i + 256]])).permute(0, 3, 1, 2).float() / 255
                e.append(m.pool(m.features((x - m.mean) / m.std)).flatten(1))
            e = torch.cat(e).numpy()
            out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return H, np.stack(out)


def download():
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not PK_DIR.exists():
        if not ZIP.exists():
            subprocess.run(["curl", "-L", "-C", "-", "-o", str(ZIP), URL], check=True)
        if not zipfile.is_zipfile(ZIP):
            ZIP.unlink()
            raise SystemExit(
                "Pakistan verisi otomatik indirilemedi (Mendeley tarayıcı doğrulaması istiyor).\n"
                "Tarayıcıda https://data.mendeley.com/datasets/3mbnb82mxd/2 adresinden 'Download All' ile indirip\n"
                f"zip dosyasını şu adla kaydedin: {ZIP}")
        with zipfile.ZipFile(ZIP) as z:
            members = [m for m in z.namelist() if f"/{RAW_SUB}/" in m or m.endswith(("README.md", "License.txt"))]
            z.extractall(PK_DIR, members=members or None)
        for inner in list(PK_DIR.rglob("*.zip")):  # Mendeley "Download All" zip içinde zip verebilir
            with zipfile.ZipFile(inner) as z:
                z.extractall(inner.parent)
            inner.unlink()


def build_index() -> pd.DataFrame:
    rows, unknown = [], {}
    for p in sorted(PK_DIR.rglob("*")):
        if RAW_SUB not in p.parts:
            continue
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        lab = None
        for part in reversed(p.relative_to(PK_DIR).parts[:-1]):  # en yakın tanınan klasör adı
            if _norm(part) in PK_TO_PV:
                lab = PK_TO_PV[_norm(part)]
                break
        if lab is None:
            key = "/".join(p.relative_to(PK_DIR).parts[:-1])
            unknown[key] = unknown.get(key, 0) + 1
            continue
        rows.append(dict(path=str(p), label_name=lab))
    if unknown:
        print("eşlenemeyen klasörler (atlandı):", unknown)
    return pd.DataFrame(rows)


def main(workers: int = 8, test_frac: float = 0.2, seed: int = C.SEED):
    download()
    df = build_index()
    print("Pakistan görüntü:", len(df), df.label_name.value_counts().to_dict())
    n = len(df)
    arr = np.lib.format.open_memmap(IMAGES, mode="w+", dtype=np.uint8, shape=(n, C.IMG_SIZE, C.IMG_SIZE, 3))
    metas = []
    with Pool(workers) as pool:
        for i, (meta, img) in enumerate(pool.imap(_process, df.path.tolist(), chunksize=32)):
            metas.append(meta)
            if img is not None:
                arr[i] = img
    arr.flush()
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(metas)], axis=1)
    df["pk_idx"] = np.arange(n)
    classes = json.loads((C.CACHE_DIR / "classes.json").read_text())
    df["label"] = df.label_name.map({c: i for i, c in enumerate(classes)})
    rep = {"toplam": n}
    df["drop_reason"] = ""
    df.loc[~df.ok.astype(bool), "drop_reason"] = "bozuk"
    ok = df.drop_reason == ""
    df.loc[ok & (df[["width", "height"]].min(axis=1) < 32), "drop_reason"] = "cok_kucuk"

    # birebir kopya: farklı etiketle geçiyorsa hepsi (çelişkili), aynı etiketse ilki dışındakiler çıkar
    ok = df.drop_reason == ""
    g = df[ok].groupby("md5").label_name.nunique()
    conflict = set(g[g > 1].index)
    df.loc[ok & df.md5.isin(conflict), "drop_reason"] = "celiskili_etiket"
    ok = df.drop_reason == ""
    df.loc[ok & df[ok].duplicated("md5"), "drop_reason"] = "birebir_kopya"

    # sızıntı / kirlilik: PlantDoc doğrulama+test (ve temizlikte çıkarılanlar) ile pHash <= 10 -> çıkar;
    # PlantVillage'deki herhangi bir görüntüyle pHash <= 4 -> çıkar (laboratuvar kopyası olabilir)
    full = pd.read_csv(C.CACHE_DIR / "index_full.csv", dtype={"pd_class": str})
    clean = pd.read_csv(C.CACHE_DIR / "index_clean.csv", dtype={"pd_class": str})
    pd_train = set(clean[(clean.source == "pd") & (clean.split == "train")].path)
    pd_other = full[(full.source == "pd") & full.ok.astype(bool) & ~full.path.isin(pd_train)]
    pv_all = full[(full.source == "pv") & full.ok.astype(bool)]
    ok = df.drop_reason == ""
    hs = df[ok].phash.tolist()
    d_pd = _hamming_matrix(hs, pd_other.phash.tolist()).min(1)
    d_pv = np.concatenate([_hamming_matrix(hs, pv_all.phash.tolist()[i:i + 8000]).min(1, keepdims=True)
                           for i in range(0, len(pv_all), 8000)], axis=1).min(1)
    # Bu veri setindeki görüntülerin bir kısmı aslında PlantDoc'tan (kırpılmış/döndürülmüş, bazen farklı etiketle)
    # alınmıştır ve klasörde döndürülmüş kopyalar (_change_90 vb.) ile aynı yaprağın seri çekimleri vardır.
    # pHash tek başına bunları yakalamaz: döndürme/çevirmeye duyarsız pHash + E3 öznitelik benzerliği
    # (8 döndürme/çevirme varyantının en yükseği) + dosya adı kullanılır. Eşikler örnek çiftlere bakılarak seçildi.
    idx = df.index[ok]
    df.loc[idx[d_pd <= 10], "drop_reason"] = "pd_val_test_benzeri"
    df.loc[idx[(d_pv <= 4) & (df.loc[idx, "drop_reason"] == "")], "drop_reason"] = "pv_kopyasi"
    rep["pd_val_test_min_hamming_hist"] = {"<=4": int((d_pd <= 4).sum()), "<=10": int((d_pd <= 10).sum())}
    rep["pv_min_hamming_hist"] = {"<=4": int((d_pv <= 4).sum()), "<=8": int((d_pv <= 8).sum())}

    for fname, why in MANUAL_DROP.items():
        df.loc[(df.path.map(lambda p: Path(p).name) == fname) & (df.drop_reason == ""), "drop_reason"] = why
    pd_all = full[(full.source == "pd") & full.ok.astype(bool)].reset_index(drop=True)
    ok = df.drop_reason == ""
    sub = df[ok]
    pk_imgs = [np.asarray(arr[i]) for i in sub.pk_idx]
    pd_arr = np.load(C.CACHE_DIR / "images.npy", mmap_mode="r")
    pd_imgs = [np.asarray(pd_arr[i]) for i in pd_all.cache_idx]
    h8, e8 = _d8_signatures(pk_imgs)                 # (N,8) pHash, (8,N,D) öznitelik
    hpd, epd = _d8_signatures(pd_imgs, variants=1)
    H_pd = np.min([_ham(h8[:, k], hpd[:, 0]) for k in range(8)], 0)
    S_pd = np.max(e8 @ epd[0].T, 0)
    pd_names = set(pd_all.path.map(_fname_key))
    name_hit = sub.path.map(_fname_key).isin(pd_names).to_numpy()
    pd_copy = (H_pd.min(1) <= PD_HAM) | (S_pd.max(1) >= PD_COS) | name_hit
    df.loc[sub.index[pd_copy], "drop_reason"] = "plantdoc_kopyasi"
    rep["plantdoc_kopyasi"] = {"invariant_phash": int((H_pd.min(1) <= PD_HAM).sum()),
                               "oznitelik_benzerligi": int((S_pd.max(1) >= PD_COS).sum()),
                               "dosya_adi": int(name_hit.sum()), "toplam": int(pd_copy.sum())}

    # kalanlar arasında aynı yaprak/fotoğraf grupları (bölme bunları ayırmaz)
    keep = ~pd_copy
    sub, h8, e8 = sub[keep], h8[keep], e8[:, keep]
    H = np.min([_ham(h8[:, k], h8[:, 0]) for k in range(8)], 0)
    S = np.max(np.einsum("knd,md->knm", e8, e8[0]), 0)
    base = sub.path.map(_base_key).to_numpy()
    same = (H <= GROUP_HAM) | (S >= GROUP_COS) | (base[:, None] == base[None, :])
    np.fill_diagonal(same, False)
    near = np.argwhere(np.triu(same | same.T, 1))
    parent = list(range(len(sub)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in near:
        parent[find(a)] = find(b)
    groups = np.array([find(i) for i in range(len(sub))])
    rep["yakin_kopya_cifti"] = int(len(near))
    rep["en_buyuk_grup"] = int(pd.Series(groups).value_counts().max())
    # aynı fotoğrafın kopyası olduğu kesin olan (sıkı eşik) ama etiketi farklı çiftler: ikisi de çıkar.
    # Gevşek eşikle oluşan gruplar yalnızca bölme içindir; içlerinde farklı etiket olması normaldir.
    strict = (H <= 8) | (S >= 0.97) | (base[:, None] == base[None, :])
    np.fill_diagonal(strict, False)
    lab = sub.label.to_numpy()
    conflict = (strict | strict.T) & (lab[:, None] != lab[None, :])
    bad = conflict.any(1)
    rep["celiskili_kopya_cifti"] = int(np.triu(conflict, 1).sum())
    if bad.any():
        df.loc[sub.index[bad], "drop_reason"] = "celiskili_yakin_kopya"
        sub, groups = sub[~bad], groups[~bad]
    from sklearn.model_selection import StratifiedGroupKFold
    k = int(round(1 / test_frac))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    _, te = next(sgkf.split(np.zeros(len(sub)), sub.label.to_numpy(), groups))
    split = np.array(["train"] * len(sub), dtype=object)
    split[te] = "test"
    df["split"] = ""
    df.loc[sub.index, "split"] = split
    df["group"] = -1
    df.loc[sub.index, "group"] = groups

    rep["cikarilan"] = df[df.drop_reason != ""].drop_reason.value_counts().to_dict()
    rep["son_dagilim"] = df[df.drop_reason == ""].groupby(["split", "label_name"]).size().unstack(0).fillna(0)\
        .astype(int).to_dict()
    df.to_csv(INDEX, index=False)
    (C.RES_DIR / "pk_quality_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    return df, rep


if __name__ == "__main__":
    main()
