"""E4 deneyi: E3 + Pakistan domates tarla fotoğrafları (eğitim kısmı).

Mevcut sonuçlara ve demo modeline DOKUNMAZ: çıktılar outputs/results/e4/ ve outputs/checkpoints/E4_*.pt.
Önkoşul: python -m src.synth  ve  python -m src.extra_pk

Ayrıca kayıtlı E3 modeli Pakistan TEST kümesinde ölçülür (E3 bu veriyi hiç görmedi: bağımsız gerçek ortam testi).
Kullanım: python -m src.run_e4 [--epochs 30]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from . import config as C
from .data import CachedImages, load_prepared, train_transform
from .evaluate import compute_metrics, restrict, top_confusions
from .extra_pk import IMAGES as PK_IMAGES, INDEX as PK_INDEX
from .model import PlantCNN, count_params, load_model, save_model
from .run_e3 import ArrayImages, _ds, build_train_set
from .train import predict, set_seed, train_model

NAME = "E4_pakistan"
LABEL = "E3 + Pakistan domates tarla fotoğrafları"
PK_REPEAT = 5  # PlantDoc ile aynı: az sayıda gerçek fotoğraf her epoch 5 kez görülür
OUT = C.RES_DIR / "e4"


def pk_sets():
    pk = pd.read_csv(PK_INDEX)
    pk = pk[pk.drop_reason.isna() | (pk.drop_reason == "")]
    arr = np.load(PK_IMAGES, mmap_mode="r")
    return pk[pk.split == "train"], pk[pk.split == "test"], arr


def _eval(model, ds, classes, workers, pd_classes=None):
    lg, y = predict(model, ds, num_workers=workers)
    m = compute_metrics(y, lg, classes)
    m["top_confusions"] = top_confusions(y, lg.argmax(1), classes, k=10)
    if pd_classes is not None:
        m["restricted_to_pd_classes"] = {k: v for k, v in compute_metrics(
            y, restrict(lg, pd_classes), classes).items() if k != "per_class"}
    return m, lg, y


def run(epochs=30, batch_size=128, lr=1e-3, patience=5, workers=8, seed=C.SEED):
    OUT.mkdir(parents=True, exist_ok=True)
    clean, full, classes, images = load_prepared()
    norm = json.loads((C.CACHE_DIR / "norm.json").read_text())
    pv, pdd = clean[clean.source == "pv"], clean[clean.source == "pd"]
    pk_tr, pk_te, pk_arr = pk_sets()
    pd_classes = sorted(pdd.label.unique().tolist())
    sets = {"pv_test": _ds(pv[pv.split == "test"]), "pd_test": _ds(pdd[pdd.split == "test"]),
            "pv_val": _ds(pv[pv.split == "val"]), "pd_val": _ds(pdd[pdd.split == "val"]),
            "pk_test": ArrayImages(pk_arr[pk_te.pk_idx.to_numpy()], pk_te.label.to_numpy())}
    lines = []

    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    # 1) E3 (mevcut nihai model) Pakistan testinde: bağımsız gerçek ortam ölçümü
    e3, e3_classes, _ = load_model(C.CKPT_DIR / "E3_gercekci.pt")
    assert list(e3_classes) == list(classes)
    m, lg, y = _eval(e3, sets["pk_test"], classes, workers)
    log(f"[E3_gercekci] pk_test (hiç görmediği veri): acc {m['accuracy']:.4f} | F1 {m['f1_macro']:.4f}")
    (OUT / "e3_pk_test.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
    np.savez_compressed(OUT / "e3_pk_test_logits.npz", logits=lg, y=y)

    # 2) E4 eğitimi
    set_seed(seed)
    base, n_crops = build_train_set(pv[pv.split == "train"], pdd[pdd.split == "train"])
    pk_ds = ArrayImages(pk_arr[pk_tr.pk_idx.to_numpy()], pk_tr.label.to_numpy(), train_transform())
    tr_ds = ConcatDataset([base] + [pk_ds] * PK_REPEAT)
    va = pd.concat([pv[pv.split == "val"], pdd[pdd.split == "val"]])
    model = PlantCNN(num_classes=len(classes), batchnorm=True, dropout=0.4, mean=norm["mean"], std=norm["std"])
    log(f"=== {NAME} ({LABEL}) | parametre: {count_params(model):,} | train {len(tr_ds)} "
        f"(Pakistan {len(pk_tr)} x{PK_REPEAT}) | val {len(va)} | seed {seed}")
    t0 = time.time()
    h = train_model(model, tr_ds, _ds(va), epochs=epochs, batch_size=batch_size, lr=lr, patience=patience,
                    num_workers=workers, seed=seed, name=NAME, log=log)
    h["train_minutes"] = (time.time() - t0) / 60
    save_model(model, C.CKPT_DIR / f"{NAME}.pt", classes, {"experiment": NAME, "best_epoch": int(h["best_epoch"])})
    res = {"label": LABEL, "params": count_params(model), "n_train": len(tr_ds), "n_pk_train": len(pk_tr),
           "n_pk_test": len(pk_te), "best_epoch": h["best_epoch"], "epochs_run": len(h["epoch"]),
           "train_minutes": h["train_minutes"]}
    store = {}
    for sname, ds in sets.items():
        m, lg, y = _eval(model, ds, classes, workers, pd_classes if sname == "pd_test" else None)
        store[sname], store[sname + "__y"] = lg, y
        res[sname] = m
        log(f"[{NAME}] {sname}: acc {m['accuracy']:.4f} | P {m['precision_macro']:.4f} | "
            f"R {m['recall_macro']:.4f} | F1 {m['f1_macro']:.4f}")
    (OUT / "metrics_e4.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (OUT / "history_e4.json").write_text(json.dumps(h, indent=1))
    np.savez_compressed(OUT / "logits_e4.npz", **store)
    (OUT / "train_log_e4.txt").write_text("\n".join(lines))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run(epochs=a.epochs, workers=a.workers)
