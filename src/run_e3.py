"""E3 deneyi: E2 + gerçek ortama benzetme (arka plan kompoziti + PlantDoc yaprak kırpıntıları).

Mevcut sonuçlara DOKUNMAZ: çıktılar outputs/results/e3/ ve outputs/checkpoints/E3_*.pt'ye yazılır.
Önkoşul: python -m src.synth

Kullanım: python -m src.run_e3 [--epochs 30]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from . import config as C
from .data import CachedImages, load_prepared, train_transform
from .evaluate import compute_metrics, restrict, top_confusions
from .model import PlantCNN, count_params, save_model
from .run_experiments import PD_REPEAT
from .synth import BGS, CROPS, CROPS_CSV, MASKS
from .train import predict, set_seed, train_model

NAME = "E3_gercekci"
LABEL = "Geliştirilmiş CNN + PlantDoc + gerçekçi arka plan"
P_COMPOSITE = 0.6   # PV eğitim görüntüsünün arka planının değiştirilme olasılığı
CROP_REPEAT = 3     # PlantDoc yaprak kırpıntılarının epoch başına tekrar sayısı
OUT = C.RES_DIR / "e3"


class CompositeImages(Dataset):
    """PV görüntüsü + maske: p olasılıkla yaprak (rastgele ölçek/konum) gerçek bir arka plan parçasına yapıştırılır."""

    def __init__(self, cache_idx, labels, p=P_COMPOSITE, transform=None):
        self.cache_idx = np.asarray(cache_idx)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.p, self.transform = p, transform
        self._img = self._msk = self._bg = None

    def __len__(self):
        return len(self.cache_idx)

    def _open(self):
        self._img = np.load(C.CACHE_DIR / "images.npy", mmap_mode="r")
        self._msk = np.load(MASKS, mmap_mode="r")
        self._bg = np.load(BGS)

    def __getitem__(self, i):
        if self._img is None:
            self._open()
        ci = self.cache_idx[i]
        x = np.array(self._img[ci], copy=True)
        m = self._msk[ci]
        rng = np.random.default_rng()
        if len(self._bg) and m.any() and rng.random() < self.p:
            S = x.shape[0]
            bg = self._bg[rng.integers(len(self._bg))]
            bg = np.rot90(bg, rng.integers(4)).copy()
            if rng.random() < 0.5:
                bg = bg[:, ::-1].copy()
            s = int(S * rng.uniform(0.55, 1.0))  # sahnede yaprak daha küçük görünebilir
            leaf = np.asarray(Image.fromarray(x).resize((s, s), Image.Resampling.BILINEAR), dtype=np.float32)
            mk = np.asarray(Image.fromarray(np.asarray(m)).resize((s, s), Image.Resampling.BILINEAR),
                            dtype=np.float32)[..., None] / 255.0
            oy, ox = rng.integers(0, S - s + 1), rng.integers(0, S - s + 1)
            out = bg.astype(np.float32)
            out[oy:oy + s, ox:ox + s] = leaf * mk + out[oy:oy + s, ox:ox + s] * (1 - mk)
            x = out.clip(0, 255).astype(np.uint8)
        t = torch.from_numpy(x).permute(2, 0, 1)
        if self.transform is not None:
            t = self.transform(t)
        return t, self.labels[i]


class ArrayImages(Dataset):
    def __init__(self, arr, labels, transform=None):
        self.arr, self.labels, self.transform = arr, np.asarray(labels, dtype=np.int64), transform

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        t = torch.from_numpy(np.array(self.arr[i], copy=True)).permute(2, 0, 1)
        return (self.transform(t) if self.transform else t), self.labels[i]


def build_train_set(pv_tr, pd_tr):
    tf = train_transform()
    parts = [CompositeImages(pv_tr.cache_idx, pv_tr.label, transform=tf)]
    pdx = pd.concat([pd_tr] * PD_REPEAT)
    parts.append(CachedImages(C.CACHE_DIR / "images.npy", pdx.cache_idx.to_numpy(), pdx.label.to_numpy(), tf))
    crops = np.load(CROPS)
    if len(crops):
        lab = pd.read_csv(CROPS_CSV).label.to_numpy()
        parts += [ArrayImages(crops, lab, tf)] * CROP_REPEAT
    return ConcatDataset(parts), len(crops)


def _ds(df):
    return CachedImages(C.CACHE_DIR / "images.npy", df.cache_idx.to_numpy(), df.label.to_numpy())


def run(epochs=30, batch_size=128, lr=1e-3, patience=5, workers=8, seed=C.SEED):
    OUT.mkdir(parents=True, exist_ok=True)
    clean, full, classes, images = load_prepared()
    norm = json.loads((C.CACHE_DIR / "norm.json").read_text())
    pv, pdd = clean[clean.source == "pv"], clean[clean.source == "pd"]
    sets = {"pv_test": pv[pv.split == "test"], "pd_test": pdd[pdd.split == "test"],
            "pv_val": pv[pv.split == "val"], "pd_val": pdd[pdd.split == "val"]}
    pd_classes = sorted(pdd.label.unique().tolist())
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    set_seed(seed)
    tr_ds, n_crops = build_train_set(pv[pv.split == "train"], pdd[pdd.split == "train"])
    va = pd.concat([pv[pv.split == "val"], pdd[pdd.split == "val"]])
    model = PlantCNN(num_classes=len(classes), batchnorm=True, dropout=0.4, mean=norm["mean"], std=norm["std"])
    log(f"=== {NAME} ({LABEL}) | parametre: {count_params(model):,} | train {len(tr_ds)} "
        f"(PD kırpıntı {n_crops} x{CROP_REPEAT}) | val {len(va)} | seed {seed}")
    t0 = time.time()
    h = train_model(model, tr_ds, _ds(va), epochs=epochs, batch_size=batch_size, lr=lr, patience=patience,
                    num_workers=workers, seed=seed, name=NAME, log=log)
    h["train_minutes"] = (time.time() - t0) / 60
    save_model(model, C.CKPT_DIR / f"{NAME}.pt", classes, {"experiment": NAME, "best_epoch": int(h["best_epoch"])})
    res = {"label": LABEL, "params": count_params(model), "n_train": len(tr_ds), "n_crops": n_crops,
           "best_epoch": h["best_epoch"], "epochs_run": len(h["epoch"]), "train_minutes": h["train_minutes"],
           "p_composite": P_COMPOSITE, "crop_repeat": CROP_REPEAT}
    store = {}
    for sname, sdf in sets.items():
        lg, y = predict(model, _ds(sdf), num_workers=workers)
        store[sname], store[sname + "__y"] = lg, y
        m = compute_metrics(y, lg, classes)
        m["top_confusions"] = top_confusions(y, lg.argmax(1), classes, k=10)
        if sname == "pd_test":
            m["restricted_to_pd_classes"] = {k: v for k, v in compute_metrics(
                y, restrict(lg, pd_classes), classes).items() if k != "per_class"}
        res[sname] = m
        log(f"[{NAME}] {sname}: acc {m['accuracy']:.4f} | P {m['precision_macro']:.4f} | "
            f"R {m['recall_macro']:.4f} | F1 {m['f1_macro']:.4f}")
    (OUT / "metrics_e3.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (OUT / "history_e3.json").write_text(json.dumps(h, indent=1))
    np.savez_compressed(OUT / "logits_e3.npz", **store)
    (OUT / "train_log_e3.txt").write_text("\n".join(lines))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run(epochs=a.epochs, workers=a.workers)
