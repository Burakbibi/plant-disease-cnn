"""Metrikler (accuracy, precision, recall, F1, confusion matrix), grafikler ve Grad-CAM."""
from __future__ import annotations

import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

matplotlib.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
                            "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def pretty(c: str) -> str:
    plant, _, dis = c.partition("___")
    plant = plant.replace("_(maize)", "").replace("_(including_sour)", "").replace(",_bell", " (bell)")
    dis = dis.replace("_", " ").strip()
    return f"{plant.replace('_', ' ')}: {dis}"


def softmax(logits):
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def restrict(logits, allowed):
    """Yalnızca izin verilen sınıflar arasında tahmin (diğer logitler -inf)."""
    out = np.full_like(logits, -np.inf)
    out[:, allowed] = logits[:, allowed]
    return out


def compute_metrics(y, logits, classes):
    pred = logits.argmax(1)
    labels = np.unique(y)  # yalnızca test kümesinde bulunan sınıflar üzerinden ortalama
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    pm, rm, fm, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    _, _, fw, _ = precision_recall_fscore_support(y, pred, labels=labels, average="weighted", zero_division=0)
    top3 = (np.argsort(-logits, 1)[:, :3] == y[:, None]).any(1).mean()
    return {
        "n": int(len(y)), "n_classes_present": int(len(labels)),
        "accuracy": float(accuracy_score(y, pred)), "top3_accuracy": float(top3),
        "precision_macro": float(pm), "recall_macro": float(rm), "f1_macro": float(fm), "f1_weighted": float(fw),
        "per_class": {classes[l]: {"precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)}
                      for l, a, b, c, d in zip(labels, p, r, f, s)},
    }


def top_confusions(y, pred, classes, k=10):
    cm = confusion_matrix(y, pred, labels=np.arange(len(classes)))
    np.fill_diagonal(cm, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-cm, axis=None), cm.shape))[0][:k]
    return [{"true": classes[i], "pred": classes[j], "count": int(cm[i, j])} for i, j in idx if cm[i, j] > 0]


# --------------------------------------------------------------------------- grafikler
def plot_history(hists: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, (name, h) in enumerate(hists.items()):
        c = f"C{i}"
        for ax, key, lab in ((axes[0], "loss", "Kayıp (loss)"), (axes[1], "acc", "Doğruluk (accuracy)")):
            ax.plot(h["epoch"], h[f"train_{key}"], c=c, ls="--", lw=1.2, label=f"{name} – eğitim")
            ax.plot(h["epoch"], h[f"val_{key}"], c=c, lw=1.8, label=f"{name} – doğrulama")
            ax.set_xlabel("Epoch"); ax.set_title(lab)
        axes[0].axvline(h["best_epoch"], c=c, lw=0.8, alpha=0.5)
    axes[1].legend(fontsize=7, frameon=False)
    axes[0].set_yscale("log")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_confusion(y, pred, classes, path, title="", labels=None):
    """labels verilirse yalnızca o sınıflar gösterilir; bu sınıflar dışındaki tahminler 'Diğer' sütununa yazılır
    (hiçbir örnek kaybolmaz, satır toplamı = o sınıfın test örnek sayısı)."""
    labels = np.arange(len(classes)) if labels is None else np.asarray(labels)
    y, pred = np.asarray(y), np.asarray(pred)
    keep = np.isin(y, labels)
    y, pred = y[keep], pred[keep]
    other = not np.isin(pred, labels).all() and len(labels) < len(classes)
    pos = {l: k for k, l in enumerate(labels)}
    n = len(labels)
    cm = np.zeros((n, n + int(other)))
    for t, p in zip(y, pred):
        cm[pos[t], pos.get(p, n)] += 1
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    m = cm.shape[1]
    fig, ax = plt.subplots(figsize=(0.24 * m + 2.5, 0.24 * n + 2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    names = [pretty(classes[i]) for i in labels]
    ax.set_xticks(range(m), names + (["Diğer (bu testte olmayan sınıflar)"] if other else []),
                  rotation=90, fontsize=6)
    ax.set_yticks(range(n), names, fontsize=6)
    ax.set_xlabel("Tahmin edilen sınıf"); ax.set_ylabel("Gerçek sınıf"); ax.set_title(title)
    for i in range(n):
        for j in range(m):
            if cmn[i, j] >= 0.05 and (i != j or cmn[i, j] < 0.995):
                ax.text(j, i, f"{cmn[i, j]:.2f}"[1:] if cmn[i, j] < 1 else "1", ha="center", va="center",
                        fontsize=4.5, color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.03, pad=0.02, label="Satır bazında oran (recall)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_per_class_f1(metrics_by_name: dict, path, classes):
    names = list(metrics_by_name)
    present = [c for c in classes if all(c in metrics_by_name[n]["per_class"] for n in names)]
    order = sorted(present, key=lambda c: metrics_by_name[names[-1]]["per_class"][c]["f1"])
    fig, ax = plt.subplots(figsize=(7, 0.17 * len(order) + 1))
    h = 0.8 / len(names)
    for i, n in enumerate(names):
        ax.barh(np.arange(len(order)) + i * h, [metrics_by_name[n]["per_class"][c]["f1"] for c in order],
                height=h, label=n)
    ax.set_yticks(np.arange(len(order)) + h * (len(names) - 1) / 2, [pretty(c) for c in order], fontsize=6)
    ax.set_xlabel("F1"); ax.set_xlim(0, 1); ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_examples(images, y, logits, classes, idx, path, ncols=6, title=""):
    probs = softmax(logits)
    idx = list(idx)
    nrows = int(np.ceil(len(idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.8 * ncols, 2.1 * nrows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, i in zip(np.ravel(axes), idx):
        p = probs[i].argmax()
        ax.imshow(images[i])
        ok = p == y[i]
        ax.set_title(f"G: {pretty(classes[y[i]])}\nT: {pretty(classes[p])} ({probs[i, p]:.0%})", fontsize=5.5,
                     color="green" if ok else "crimson")
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# --------------------------------------------------------------------------- Grad-CAM
def gradcam(model, x_uint8: np.ndarray, target=None):
    """Son evrişim bloğu için Grad-CAM. x_uint8: (N,H,W,3). (ısı haritaları [N,H,W], tahminler) döndürür."""
    device = next(model.parameters()).device
    model.eval()
    layer = model.features[-1]
    acts, grads = {}, {}
    def fwd_hook(m, i, o):
        acts["a"] = o
        o.register_hook(lambda g: grads.__setitem__("g", g))

    h1 = layer.register_forward_hook(fwd_hook)
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).permute(0, 3, 1, 2).float().div(255).to(device)
    logits = model(x)
    pred = logits.argmax(1)
    tgt = pred if target is None else torch.as_tensor(target, device=device)
    model.zero_grad()
    logits.gather(1, tgt[:, None]).sum().backward()
    h1.remove()
    w = grads["g"].mean((2, 3), keepdim=True)
    cam = torch.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / cam.flatten(1).amax(1).clamp_min(1e-8)[:, None, None]
    return cam.detach().cpu().numpy(), pred.cpu().numpy()


def plot_gradcam(images, cams, titles, path, ncols=6):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.9 * ncols, 2.45 * nrows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, im, cam, t in zip(np.ravel(axes), images, cams, titles):
        ax.imshow(im); ax.imshow(cam, cmap="jet", alpha=0.4); ax.set_title(t, fontsize=5.5)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
