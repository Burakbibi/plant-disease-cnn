"""Üç model eğitir ve değerlendirir.

  E0  Temel CNN        : BatchNorm yok, Dropout yok, veri artırma yok   | eğitim: PlantVillage
  E1  Geliştirilmiş CNN: BatchNorm + Dropout + veri artırma            | eğitim: PlantVillage
  E2  E1 + PlantDoc    : E1 ile aynı mimari, eğitime PlantDoc train eklenir
  E3  E2 + gerçekçi    : PV yaprakları gerçek arka planlara yapıştırılır + PlantDoc yaprak kırpıntıları
                         (önkoşul: python -m src.synth; ayrıntı src/run_e3.py)

Her model iki test kümesinde ölçülür: PlantVillage test (laboratuvar) ve PlantDoc test (gerçek ortam).

Kullanım:
    python -m src.run_experiments                 # tam eğitim
    python -m src.run_experiments --epochs 2 --smoke
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from .data import CachedImages, load_prepared, train_transform
from .evaluate import (compute_metrics, gradcam, plot_confusion, plot_examples, plot_gradcam, plot_history,
                       plot_per_class_f1, pretty, restrict, top_confusions)
from .model import PlantCNN, count_params, load_model, save_model
from .train import get_device, predict, set_seed, train_model

EXPERIMENTS = {
    "E0_temel": dict(label="Temel CNN", batchnorm=False, dropout=0.0, augment=False, use_pd=False),
    "E1_gelistirilmis": dict(label="Geliştirilmiş CNN", batchnorm=True, dropout=0.4, augment=True, use_pd=False),
    "E2_plantdoc": dict(label="Geliştirilmiş CNN + PlantDoc", batchnorm=True, dropout=0.4, augment=True, use_pd=True),
    "E3_gercekci": dict(label="Gerçekçi arka planlı CNN (nihai)", batchnorm=True, dropout=0.4, augment=True, use_pd=True,
                        realistic=True),
}
PD_REPEAT = 5  # PlantDoc eğitim görüntüleri her epoch'ta 5 kez görülür (54 bin PV'ye karşı ~2 bin PD)


def _ds(df, labels_col="label", transform=None):
    return CachedImages(C.CACHE_DIR / "images.npy", df.cache_idx.to_numpy(), df[labels_col].to_numpy(), transform)


def run(epochs=30, batch_size=128, lr=1e-3, patience=5, workers=8, smoke=False, only=None):
    C.ensure_dirs()
    clean, full, classes, images = load_prepared()
    norm = json.loads((C.CACHE_DIR / "norm.json").read_text())
    device = get_device()
    print(f"Cihaz: {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    pv = clean[clean.source == "pv"]
    pdd = clean[clean.source == "pd"]
    sets = {"pv_test": pv[pv.split == "test"], "pd_test": pdd[pdd.split == "test"],
            "pv_val": pv[pv.split == "val"], "pd_val": pdd[pdd.split == "val"]}
    pd_classes = sorted(pdd.label.unique().tolist())  # PlantDoc'ta bulunan (eşlenmiş) sınıflar

    results, hists, logits_store = {}, {}, {}
    log_lines = []

    def log(msg):
        print(msg, flush=True)
        log_lines.append(msg)

    for name, cfg in EXPERIMENTS.items():
        if only and name not in only:
            continue
        set_seed(C.SEED)
        tr = pv[pv.split == "train"]
        va = pv[pv.split == "val"]
        if cfg["use_pd"]:
            tr = pd.concat([tr] + [pdd[pdd.split == "train"]] * PD_REPEAT)
            va = pd.concat([va, pdd[pdd.split == "val"]])
        model = PlantCNN(num_classes=len(classes), batchnorm=cfg["batchnorm"], dropout=cfg["dropout"],
                         mean=norm["mean"], std=norm["std"])
        log(f"\n=== {name} ({cfg['label']}) | parametre: {count_params(model):,} | "
            f"train {len(tr)} | val {len(va)}")
        t0 = time.time()
        if cfg.get("realistic"):
            from .synth import ensure_synth
            if not ensure_synth(allow_build=not smoke):
                log(f"[{name}] atlandı: gerçekçi arka plan verisi yok (önce: python -m src.synth)")
                continue
            from .run_e3 import build_train_set  # gerçekçi arka plan kompoziti + PlantDoc kırpıntıları
            tr_ds, _ = build_train_set(pv[pv.split == "train"], pdd[pdd.split == "train"])
        else:
            tr_ds = _ds(tr, transform=train_transform() if cfg["augment"] else None)
        h = train_model(model, tr_ds, _ds(va),
                        epochs=epochs, batch_size=batch_size, lr=lr, patience=patience, num_workers=workers,
                        seed=C.SEED, name=name, log=log)
        h["train_minutes"] = (time.time() - t0) / 60
        hists[name] = h
        save_model(model, C.CKPT_DIR / f"{name}.pt", classes,
                   {"experiment": name, "best_epoch": int(h["best_epoch"])})

        res = {"config": cfg, "params": count_params(model), "n_train": len(tr_ds), "n_val": len(va),
               "best_epoch": h["best_epoch"], "epochs_run": len(h["epoch"]), "train_minutes": h["train_minutes"]}
        for sname, sdf in sets.items():
            lg, y = predict(model, _ds(sdf), num_workers=workers)
            logits_store[f"{name}__{sname}"] = (lg, y, sdf.cache_idx.to_numpy())
            m = compute_metrics(y, lg, classes)
            m["top_confusions"] = top_confusions(y, lg.argmax(1), classes, k=10)
            if sname == "pd_test":  # yalnızca PlantDoc'ta var olan sınıflar arasından seçim (ek analiz)
                m["restricted_to_pd_classes"] = {k: v for k, v in compute_metrics(
                    y, restrict(lg, pd_classes), classes).items() if k != "per_class"}
            res[sname] = m
            log(f"[{name}] {sname}: acc {m['accuracy']:.4f} | P {m['precision_macro']:.4f} | "
                f"R {m['recall_macro']:.4f} | F1 {m['f1_macro']:.4f}")
        results[name] = res
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ kayıt
    (C.RES_DIR / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    (C.RES_DIR / "histories.json").write_text(json.dumps(hists, indent=1))
    np.savez_compressed(C.RES_DIR / "logits.npz", **{k: v[0] for k, v in logits_store.items()},
                        **{k + "__y": v[1] for k, v in logits_store.items()},
                        **{k + "__idx": v[2] for k, v in logits_store.items()})
    (C.RES_DIR / "train_log.txt").write_text("\n".join(log_lines))
    summary = pd.DataFrame([{"Model": EXPERIMENTS[n]["label"], "Test kümesi": s,
                             "Accuracy": r[s]["accuracy"], "Precision (macro)": r[s]["precision_macro"],
                             "Recall (macro)": r[s]["recall_macro"], "F1 (macro)": r[s]["f1_macro"],
                             "Top-3 acc": r[s]["top3_accuracy"]}
                            for n, r in results.items() for s in ("pv_test", "pd_test")])
    summary.to_csv(C.RES_DIR / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    make_figures(results, hists, logits_store, classes, images, pd_classes)

    if not smoke and "E2_plantdoc" in results:
        export_demo_model(results, classes)
    return results


def export_demo_model(results, classes):
    """Demo için nihai model: PlantDoc DOĞRULAMA kümesinde en yüksek macro F1 (test kümesi seçimde kullanılmaz)."""
    best = max(results, key=lambda n: results[n]["pd_val"]["f1_macro"])
    C.MODEL_DIR.mkdir(exist_ok=True)
    shutil.copy(C.CKPT_DIR / f"{best}.pt", C.MODEL_DIR / "plant_cnn.pt")
    (C.MODEL_DIR / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=1))
    (C.MODEL_DIR / "model_card.json").write_text(json.dumps({
        "experiment": best, "label": EXPERIMENTS[best]["label"], "img_size": C.IMG_SIZE,
        "pv_test": {k: results[best]["pv_test"][k] for k in ("accuracy", "f1_macro")},
        "pd_test": {k: results[best]["pd_test"][k] for k in ("accuracy", "f1_macro")},
        "selected_by": "PlantDoc doğrulama macro F1",
    }, ensure_ascii=False, indent=1))
    print(f"Demo modeli: {best} -> {C.MODEL_DIR / 'plant_cnn.pt'}")


def make_figures(results, hists, store, classes, images, pd_classes):
    F = C.FIG_DIR
    names = [n for n in EXPERIMENTS if n in results]
    lab = {n: EXPERIMENTS[n]["label"] for n in names}
    plot_history({lab[n]: hists[n] for n in names}, F / "fig_egitim_egrileri.png")

    for n in names:
        for s, title in (("pv_test", "PlantVillage test"), ("pd_test", "PlantDoc test (gerçek ortam)")):
            lg, y, _ = store[f"{n}__{s}"]
            labels = None if s == "pv_test" else sorted(set(y.tolist()))  # yalnızca testte bulunan sınıflar
            plot_confusion(y, lg.argmax(1), classes, F / f"fig_cm_{n}_{s}.png",
                           title=f"{lab[n]} – {title}", labels=labels)

    if "E0_temel" in results and "E1_gelistirilmis" in results:
        plot_per_class_f1({lab[n]: results[n]["pv_test"] for n in ("E0_temel", "E1_gelistirilmis")},
                          F / "fig_sinif_f1_pv.png", classes)
    pd_names = [n for n in ("E1_gelistirilmis", "E2_plantdoc", "E3_gercekci") if n in results]
    if pd_names:
        plot_per_class_f1({lab[n]: results[n]["pd_test"] for n in pd_names}, F / "fig_sinif_f1_pd.png", classes)

    rng = np.random.default_rng(C.SEED)
    for n in names:
        for s in ("pv_test", "pd_test"):
            lg, y, idx = store[f"{n}__{s}"]
            wrong = np.where(lg.argmax(1) != y)[0]
            if len(wrong) == 0:
                continue
            pick = rng.choice(wrong, size=min(12, len(wrong)), replace=False)
            plot_examples(images[idx[pick]], y[pick], lg[pick], classes, range(len(pick)),
                          F / f"fig_hatalar_{n}_{s}.png", title=f"{lab[n]} – yanlış tahmin örnekleri ({s})")

    # Grad-CAM: aynı PlantDoc test görüntülerinde modelin nereye baktığı
    final = "E3_gercekci" if "E3_gercekci" in results else "E2_plantdoc"
    gc_names = [n for n in ("E1_gelistirilmis", final) if n in results]
    if gc_names:
        _, y, idx = store[f"{gc_names[0]}__pd_test"]
        pick = np.sort(np.random.default_rng(7).choice(len(y), size=min(6, len(y)), replace=False))
        imgs, cams, titles = [], [], []
        for n in gc_names:
            model, _, _ = load_model(C.CKPT_DIR / f"{n}.pt")
            model.to(get_device())
            cam, pred = gradcam(model, images[idx[pick]])
            for j, k in enumerate(pick):
                imgs.append(images[idx[k]]); cams.append(cam[j])
                ok = "✓" if pred[j] == y[k] else "✗"
                titles.append(f"{lab[n]}\nG: {pretty(classes[y[k]])}\nT: {pretty(classes[pred[j]])} {ok}")
        plot_gradcam(imgs, cams, titles, F / "fig_gradcam_pd.png", ncols=len(pick))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    run(a.epochs, a.batch_size, a.lr, a.patience, a.workers, a.smoke, a.only)
