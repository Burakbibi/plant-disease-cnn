"""Test metrikleri için %95 bootstrap güven aralıkları ve modeller arası eşleştirilmiş (paired) farklar.

Test görüntüleri yerine koymalı yeniden örneklenir (2000 tekrar); accuracy ve macro F1 her örneklemde yeniden
hesaplanır. Eşleştirilmiş farkta iki model AYNI yeniden örneklenmiş görüntüler üzerinde karşılaştırılır.
PlantDoc testinde görüntüler fotoğraf bazında bağımsız kabul edilir (sınıf başına 3-12 görüntü olduğundan
aralıklar geniştir; bu, küçük test kümesinin gerçek belirsizliğini yansıtır).

Çalıştırma: python -m src.uncertainty   ->  outputs/results/confidence_intervals.json
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import f1_score

from . import config as C

N_BOOT = 2000


def _macro_f1(y, p):
    return f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)


def bootstrap(y, preds: dict, n=N_BOOT, seed=C.SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    out = {k: {"acc": np.empty(n), "f1": np.empty(n)} for k in preds}
    for b in range(n):
        yb = y[idx[b]]
        for k, p in preds.items():
            pb = p[idx[b]]
            out[k]["acc"][b] = (pb == yb).mean()
            out[k]["f1"][b] = _macro_f1(yb, pb)
    return out


def _ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return [float(lo), float(hi)]


def main():
    z = np.load(C.RES_DIR / "logits.npz")
    names = sorted({k.split("__")[0] for k in z.files})
    res = {"n_boot": N_BOOT, "models": {}, "paired": {}}
    for s in ("pv_test", "pd_test", "pd_val"):
        keys = [n for n in names if f"{n}__{s}" in z.files]
        if not keys:
            continue
        y = z[f"{keys[0]}__{s}__y"]
        preds = {n: z[f"{n}__{s}"].argmax(1) for n in keys}
        bs = bootstrap(y, preds)
        for n in keys:
            p = preds[n]
            res["models"].setdefault(n, {})[s] = {
                "n": int(len(y)), "acc": float((p == y).mean()), "acc_ci95": _ci(bs[n]["acc"]),
                "f1_macro": float(_macro_f1(y, p)), "f1_ci95": _ci(bs[n]["f1"])}
        for a, b in (("E3_gercekci", "E2_plantdoc"), ("E2_plantdoc", "E1_gelistirilmis"),
                     ("E1_gelistirilmis", "E0_temel")):
            if a in preds and b in preds:
                d_acc, d_f1 = bs[a]["acc"] - bs[b]["acc"], bs[a]["f1"] - bs[b]["f1"]
                res["paired"][f"{a}-{b}__{s}"] = {
                    "d_acc": float((preds[a] == y).mean() - (preds[b] == y).mean()), "d_acc_ci95": _ci(d_acc),
                    "d_f1": float(_macro_f1(y, preds[a]) - _macro_f1(y, preds[b])), "d_f1_ci95": _ci(d_f1),
                    "p_better_f1": float((d_f1 > 0).mean())}
    (C.RES_DIR / "confidence_intervals.json").write_text(json.dumps(res, indent=1))
    for n, d in res["models"].items():
        for s, v in d.items():
            print(f"{n:18s} {s}: acc {v['acc']:.3f} [{v['acc_ci95'][0]:.3f}, {v['acc_ci95'][1]:.3f}] | "
                  f"F1 {v['f1_macro']:.3f} [{v['f1_ci95'][0]:.3f}, {v['f1_ci95'][1]:.3f}]")
    for k, v in res["paired"].items():
        print(f"{k}: dAcc {v['d_acc']:+.3f} {np.round(v['d_acc_ci95'], 3)} | dF1 {v['d_f1']:+.3f} "
              f"{np.round(v['d_f1_ci95'], 3)} | P(F1 daha iyi) {v['p_better_f1']:.3f}")
    return res


if __name__ == "__main__":
    main()
