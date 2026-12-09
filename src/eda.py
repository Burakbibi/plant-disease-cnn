"""Veri keşfi (yönerge 3.3: en az 3 anlamlı görselleştirme) ve özet istatistikler.

Kullanım: python -m src.eda
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from .data import load_prepared
from .evaluate import pretty  # noqa: F401  (grafik ayarlarını da yükler)


def main():
    C.ensure_dirs()
    clean, full, classes, images = load_prepared()
    F = C.FIG_DIR
    stats = {}

    # ---------------------------------------------------------------- 1) Sınıf dağılımı
    pv = clean[clean.source == "pv"]
    pdd = clean[clean.source == "pd"]
    pv_counts = pv.groupby(["label_name", pv.split.where(pv.split == "test", "train+val")]).size().unstack(fill_value=0)
    pv_counts = pv_counts.reindex(classes, fill_value=0)
    pv_counts["toplam"] = pv_counts.sum(1)
    pv_counts = pv_counts.sort_values("toplam")
    pd_counts = pdd.groupby("label_name").size().reindex(classes, fill_value=0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 6.2), sharey=True, gridspec_kw={"width_ratios": [3, 1.3]})
    yy = np.arange(len(pv_counts))
    axes[0].barh(yy, pv_counts["train+val"], color="C0", label="Eğitim + doğrulama")
    axes[0].barh(yy, pv_counts["test"], left=pv_counts["train+val"], color="C1", label="Test")
    axes[0].set_yticks(yy, [pretty(c) for c in pv_counts.index], fontsize=6)
    axes[0].set_xlabel("Görüntü sayısı"); axes[0].set_title("PlantVillage (laboratuvar)")
    axes[0].legend(frameon=True, fontsize=7, loc="center right")
    axes[1].barh(yy, pd_counts.reindex(pv_counts.index).values, color="C2")
    axes[1].set_xlabel("Görüntü sayısı"); axes[1].set_title("PlantDoc (gerçek ortam)")
    fig.tight_layout(); fig.savefig(F / "fig_eda_sinif_dagilimi.png"); plt.close(fig)

    tot = pv_counts["toplam"]
    stats["pv"] = {"n": int(len(pv)), "n_classes": int((tot > 0).sum()),
                   "split": pv.split.value_counts().to_dict(),
                   "min_class": [pv_counts.index[0], int(tot.iloc[0])],
                   "max_class": [pv_counts.index[-1], int(tot.iloc[-1])],
                   "imbalance_ratio": float(tot.iloc[-1] / tot.iloc[0]),
                   "n_plants": int(len({c.split("___")[0] for c in classes})),
                   "n_healthy_classes": int(sum(c.endswith("healthy") for c in classes))}
    pdc = pd_counts[pd_counts > 0]
    stats["pd"] = {"n": int(len(pdd)), "n_classes": int(len(pdc)), "split": pdd.split.value_counts().to_dict(),
                   "min_class": [pdc.idxmin(), int(pdc.min())], "max_class": [pdc.idxmax(), int(pdc.max())],
                   "n_test_classes": int(pdd[pdd.split == "test"].label_name.nunique())}

    # ---------------------------------------------------------------- 2) Örnek görüntüler: PV vs PD
    show = ["Tomato___Late_blight", "Apple___Apple_scab", "Corn_(maize)___Common_rust_",
            "Grape___Black_rot", "Potato___Early_blight", "Squash___Powdery_mildew"]
    rng = np.random.default_rng(C.SEED)
    fig, axes = plt.subplots(2, len(show), figsize=(1.75 * len(show), 4.0))
    for j, c in enumerate(show):
        for i, (src, sdf) in enumerate((("PlantVillage", pv), ("PlantDoc", pdd))):
            ax = axes[i, j]; ax.axis("off")
            cand = sdf[sdf.label_name == c].cache_idx.to_numpy()
            if len(cand):
                ax.imshow(images[rng.choice(cand)])
            if i == 0:
                ax.set_title(pretty(c).replace(": ", ":\n"), fontsize=7)
        axes[0, 0].text(-12, 64, "PlantVillage", rotation=90, va="center", ha="right", fontsize=8)
        axes[1, 0].text(-12, 64, "PlantDoc", rotation=90, va="center", ha="right", fontsize=8)
    fig.tight_layout(); fig.savefig(F / "fig_eda_ornekler.png"); plt.close(fig)

    # ---------------------------------------------------------------- 3) Boyut ve renk/parlaklık analizi
    ok = full[full.ok.fillna(False).astype(bool)].copy()
    ok["parlaklik"] = 0.299 * ok.mean_r + 0.587 * ok.mean_g + 0.114 * ok.mean_b
    ok["yesil_baskinlik"] = ok.mean_g - (ok.mean_r + ok.mean_b) / 2
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    pdo, pvo = ok[ok.source == "pd"], ok[ok.source == "pv"]
    axes[0].scatter(pdo.width, pdo.height, s=4, alpha=0.4, c="C2", label=f"PlantDoc (n={len(pdo)})")
    sizes_pv = pvo.groupby(["width", "height"]).size()
    for (w, h), n in sizes_pv.items():
        axes[0].scatter([w], [h], s=40, c="C0", marker="s", label=f"PlantVillage {w}x{h} (n={n})")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("Genişlik (piksel)"); axes[0].set_ylabel("Yükseklik (piksel)")
    axes[0].set_title("Görüntü boyutları"); axes[0].legend(fontsize=6, frameon=False)
    bins = np.linspace(0, 255, 52)
    for ax, col, t in ((axes[1], "parlaklik", "Ortalama parlaklık"), (axes[2], "yesil_baskinlik",
                                                                       "Yeşil baskınlığı (G − (R+B)/2)")):
        b = bins if col == "parlaklik" else np.linspace(-40, 90, 52)
        ax.hist(pvo[col], bins=b, density=True, alpha=0.6, color="C0", label="PlantVillage")
        ax.hist(pdo[col], bins=b, density=True, alpha=0.6, color="C2", label="PlantDoc")
        ax.set_title(t); ax.set_ylabel("Yoğunluk"); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(F / "fig_eda_boyut_renk.png"); plt.close(fig)

    stats["boyut"] = {
        "pv_unique_sizes": {f"{w}x{h}": int(n) for (w, h), n in sizes_pv.items()},
        "pd_width_median": float(pdo.width.median()), "pd_height_median": float(pdo.height.median()),
        "pd_width_min_max": [int(pdo.width.min()), int(pdo.width.max())],
        "pd_height_min_max": [int(pdo.height.min()), int(pdo.height.max())],
        "modes": {f"{a}/{b}": int(v) for (a, b), v in ok.groupby(["source", "mode"]).size().items()},
    }
    stats["renk"] = {s: {"parlaklik_ort": float(g.parlaklik.mean()), "parlaklik_std": float(g.parlaklik.std()),
                         "yesil_baskinlik_ort": float(g.yesil_baskinlik.mean())}
                     for s, g in ok.groupby("source")}
    (C.RES_DIR / "eda_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
