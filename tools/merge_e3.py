"""Ayrı eğitilen E3 sonuçlarını (outputs/results/e3/) ana sonuçlarla birleştirir, yeniden eğitim yapmadan.

- E0-E2 için doğrulama kümesi metrikleri kayıtlı ağırlıklardan hesaplanır (demo modeli doğrulamaya göre seçilir)
- metrics.json, histories.json, logits.npz, summary.csv güncellenir, tüm grafikler 4 modelle yeniden çizilir
- demo modeli (models/plant_cnn.pt) PlantDoc doğrulama macro F1'i en yüksek modele ayarlanır

Not: `python -m src.run_experiments` dört modeli baştan, aynı ayarlarla eğitir; bu betik yalnızca
E3 ayrı eğitildiği için tek seferlik birleştirme amaçlıdır.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.data import CachedImages, load_prepared  # noqa: E402
from src.evaluate import compute_metrics, restrict, top_confusions  # noqa: E402
from src.model import load_model  # noqa: E402
from src.run_experiments import EXPERIMENTS, export_demo_model, make_figures  # noqa: E402
from src.train import predict  # noqa: E402


def main():
    clean, full, classes, images = load_prepared()
    pv, pdd = clean[clean.source == "pv"], clean[clean.source == "pd"]
    sets = {"pv_test": pv[pv.split == "test"], "pd_test": pdd[pdd.split == "test"],
            "pv_val": pv[pv.split == "val"], "pd_val": pdd[pdd.split == "val"]}
    pd_classes = sorted(pdd.label.unique().tolist())
    R = C.RES_DIR
    results = json.loads((R / "metrics.json").read_text())
    hists = json.loads((R / "histories.json").read_text())
    z = np.load(R / "logits.npz")
    store = {}
    for n in ("E0_temel", "E1_gelistirilmis", "E2_plantdoc"):
        for s in ("pv_test", "pd_test"):
            store[f"{n}__{s}"] = (z[f"{n}__{s}"], z[f"{n}__{s}__y"], z[f"{n}__{s}__idx"])
        model, _, _ = load_model(C.CKPT_DIR / f"{n}.pt")
        for s in ("pv_val", "pd_val"):
            sdf = sets[s]
            lg, y = predict(model, CachedImages(C.CACHE_DIR / "images.npy", sdf.cache_idx.to_numpy(),
                                                sdf.label.to_numpy()), num_workers=4)
            store[f"{n}__{s}"] = (lg, y, sdf.cache_idx.to_numpy())
            m = compute_metrics(y, lg, classes)
            m["top_confusions"] = top_confusions(y, lg.argmax(1), classes, k=10)
            results[n][s] = m
            print(n, s, f"acc {m['accuracy']:.4f} F1 {m['f1_macro']:.4f}")

    E = R / "e3"
    e3 = json.loads((E / "metrics_e3.json").read_text())
    ez = np.load(E / "logits_e3.npz")
    name = "E3_gercekci"
    res = {"config": EXPERIMENTS[name], "params": e3["params"], "n_train": e3["n_train"], "n_val": results[
        "E2_plantdoc"]["n_val"], "n_crops": e3["n_crops"], "best_epoch": e3["best_epoch"],
           "epochs_run": e3["epochs_run"], "train_minutes": e3["train_minutes"]}
    for s, sdf in sets.items():
        y = ez[s + "__y"]
        assert np.array_equal(y, sdf.label.to_numpy()), f"{s}: sıra uyuşmuyor"
        store[f"{name}__{s}"] = (ez[s], y, sdf.cache_idx.to_numpy())
        res[s] = e3[s]
    results[name] = res
    hists[name] = json.loads((E / "history_e3.json").read_text())

    (R / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    (R / "histories.json").write_text(json.dumps(hists, indent=1))
    np.savez_compressed(R / "logits.npz", **{k: v[0] for k, v in store.items()},
                        **{k + "__y": v[1] for k, v in store.items()},
                        **{k + "__idx": v[2] for k, v in store.items()})
    log = (R / "train_log.txt").read_text() + "\n\n" + (E / "train_log_e3.txt").read_text()
    (R / "train_log.txt").write_text(log)
    summary = pd.DataFrame([{"Model": EXPERIMENTS[n]["label"], "Test kümesi": s,
                             "Accuracy": r[s]["accuracy"], "Precision (macro)": r[s]["precision_macro"],
                             "Recall (macro)": r[s]["recall_macro"], "F1 (macro)": r[s]["f1_macro"],
                             "Top-3 acc": r[s]["top3_accuracy"]}
                            for n, r in results.items() for s in ("pv_test", "pd_test")])
    summary.to_csv(R / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    make_figures(results, hists, store, classes, images, pd_classes)
    export_demo_model(results, classes)


if __name__ == "__main__":
    main()
