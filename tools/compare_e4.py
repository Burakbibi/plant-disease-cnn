"""E4 (E3 + Pakistan domates fotoğrafları) ile nihai model E3'ün eşleştirilmiş bootstrap karşılaştırması.

Çıktı: outputs/results/e4/compare_e3_e4.json
Kullanım: python -m tools.compare_e4
"""
import json

import numpy as np
from sklearn.metrics import f1_score

from src import config as C

OUT = C.RES_DIR / "e4"


def _f1(y, p):
    return f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0)


def main(n=2000, seed=0):
    a = np.load(C.RES_DIR / "e3" / "logits_e3.npz")
    b = np.load(OUT / "logits_e4.npz")
    rng = np.random.default_rng(seed)
    res = {"not": "E4 - E3 farkı, puan (yüzde); [%95 eşleştirilmiş bootstrap aralığı]", "n_bootstrap": n}
    for s in ["pd_val", "pd_test", "pv_test"]:
        y = a[s + "__y"]
        assert (y == b[s + "__y"]).all()
        p3, p4 = a[s].argmax(1), b[s].argmax(1)
        da, df = [], []
        for _ in range(n):
            i = rng.integers(0, len(y), len(y))
            da.append((p4[i] == y[i]).mean() - (p3[i] == y[i]).mean())
            df.append(_f1(y[i], p4[i]) - _f1(y[i], p3[i]))
        res[s] = {
            "E3_acc": float((p3 == y).mean()), "E4_acc": float((p4 == y).mean()),
            "E3_f1": float(_f1(y, p3)), "E4_f1": float(_f1(y, p4)),
            "d_acc": float(100 * ((p4 == y).mean() - (p3 == y).mean())),
            "d_acc_ci": [float(x) for x in np.percentile(da, [2.5, 97.5]) * 100],
            "d_f1": float(100 * (_f1(y, p4) - _f1(y, p3))),
            "d_f1_ci": [float(x) for x in np.percentile(df, [2.5, 97.5]) * 100],
        }
    e3pk = json.loads((OUT / "e3_pk_test.json").read_text())
    e4 = json.loads((OUT / "metrics_e4.json").read_text())
    res["pk_test"] = {"E3_acc": e3pk["accuracy"], "E3_f1": e3pk["f1_macro"],
                      "E4_acc": e4["pk_test"]["accuracy"], "E4_f1": e4["pk_test"]["f1_macro"],
                      "n": e4["n_pk_test"], "not": "E4 bu kaynaktan eğitim fotoğrafı gördü; adil kıyas değil"}
    (OUT / "compare_e3_e4.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
