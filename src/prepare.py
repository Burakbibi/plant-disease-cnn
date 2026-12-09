"""Veriyi indirir, kalite kontrolü ve ön işlemeyi yapar, önbelleği oluşturur.

Kullanım:
    python -m src.prepare              # tam veri
    python -m src.prepare --subset 40  # hızlı deneme: her (kaynak, bölme, sınıf) için en fazla 40 görüntü
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import config as C
from .data import build_pd_index, build_pv_index, clean_and_split, download_data, process_and_cache, pv_classes


def main(subset: int | None = None, workers: int | None = None):
    C.ensure_dirs()
    download_data()

    classes = pv_classes()
    assert len(classes) == 38, f"38 sınıf bekleniyordu, {len(classes)} bulundu"
    assert set(C.PD_TO_PV.values()) <= set(classes), "PlantDoc eşleme tablosunda bilinmeyen sınıf var"

    pv = build_pv_index()
    pdi = build_pd_index()
    unknown = set(pdi.pd_class) - set(C.PD_TO_PV)
    assert not unknown, f"Eşlenmemiş PlantDoc sınıfı: {unknown}"
    df = pd.concat([pv, pdi], ignore_index=True)
    if subset:
        df = (df.sample(frac=1.0, random_state=C.SEED)
                .groupby(["source", "split", "label_name"]).head(subset)
                .sort_index().reset_index(drop=True))
    df["label"] = df.label_name.map({c: i for i, c in enumerate(classes)}).astype(int)
    print(f"İndeks: {len(df)} görüntü ({df.groupby(['source', 'split']).size().to_dict()})")

    df = process_and_cache(df, C.CACHE_DIR / "images.npy", workers=workers)
    df, clean, rep = clean_and_split(df)

    # Kanal bazlı ortalama / std: YALNIZCA PlantVillage eğitim kümesinden (test bilgisi sızmasın)
    imgs = np.load(C.CACHE_DIR / "images.npy", mmap_mode="r")
    tr_idx = clean[(clean.source == "pv") & (clean.split == "train")].cache_idx.to_numpy()
    rng = np.random.default_rng(C.SEED)
    sample = np.sort(rng.choice(tr_idx, size=min(5000, len(tr_idx)), replace=False))
    px = imgs[sample].reshape(-1, 3).astype(np.float64) / 255.0
    norm = {"mean": px.mean(0).tolist(), "std": px.std(0).tolist(), "n_images": int(len(sample))}

    df.to_csv(C.CACHE_DIR / "index_full.csv", index=False)
    clean.to_csv(C.CACHE_DIR / "index_clean.csv", index=False)
    (C.CACHE_DIR / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=1))
    (C.CACHE_DIR / "norm.json").write_text(json.dumps(norm, indent=1))
    rep["subset"] = subset
    (C.RES_DIR / "quality_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    print("normalizasyon:", norm)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    main(a.subset, a.workers)
