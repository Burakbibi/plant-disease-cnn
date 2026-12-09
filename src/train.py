"""Eğitim döngüsü: AdamW + ReduceLROnPlateau + erken durdurma (en iyi doğrulama kaybı geri yüklenir)."""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _autocast(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    return torch.autocast("cpu", enabled=False)


def make_loader(ds, batch_size, shuffle, num_workers, seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0,
                      drop_last=False, generator=g)


def _run_epoch(model, loader, device, criterion, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    tot_loss, tot_correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = x.to(device, non_blocking=True).float().div_(255)
            y = y.to(device, non_blocking=True)
            with _autocast(device):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            tot_loss += loss.item() * len(y)
            tot_correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return tot_loss / n, tot_correct / n


def train_model(model, train_ds, val_ds, *, epochs=30, batch_size=128, lr=1e-3, weight_decay=1e-4,
                patience=5, class_weights=None, num_workers=8, seed=42, name="model", log=print):
    device = get_device()
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=None if class_weights is None else
                                    torch.as_tensor(class_weights, dtype=torch.float32, device=device))
    val_criterion = nn.CrossEntropyLoss()  # doğrulama kaybı ağırlıksız (modeller arası karşılaştırılabilir)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.3, patience=2, min_lr=1e-6)
    use_fp16 = device.type == "cuda" and not torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None
    tl = make_loader(train_ds, batch_size, True, num_workers, seed)
    vl = make_loader(val_ds, batch_size * 2, False, num_workers, seed)

    hist = {k: [] for k in ("epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "sec")}
    best, best_state, best_epoch, bad = float("inf"), None, 0, 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = _run_epoch(model, tl, device, criterion, optimizer, scaler)
        va_loss, va_acc = _run_epoch(model, vl, device, val_criterion)
        cur_lr = optimizer.param_groups[0]["lr"]
        sched.step(va_loss)
        dt = time.time() - t0
        for k, v in zip(hist, (ep, tr_loss, tr_acc, va_loss, va_acc, cur_lr, dt)):
            hist[k].append(float(v))
        log(f"[{name}] epoch {ep:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f} | lr {cur_lr:.1e} | {dt:.0f}s")
        if va_loss < best - 1e-4:
            best, best_epoch, bad = va_loss, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                log(f"[{name}] erken durdurma: {patience} epoch boyunca doğrulama kaybı iyileşmedi.")
                break
    model.load_state_dict(best_state)
    hist["best_epoch"] = best_epoch
    hist["best_val_loss"] = best
    log(f"[{name}] en iyi epoch: {best_epoch} (val loss {best:.4f})")
    return hist


@torch.no_grad()
def predict(model, ds, batch_size=256, num_workers=8):
    """(logits [N,C] float32, etiketler [N]) döndürür."""
    device = get_device()
    model.to(device).eval()
    loader = make_loader(ds, batch_size, False, num_workers)
    outs, ys = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).float().div_(255)
        with _autocast(device):
            outs.append(model(x).float().cpu())
        ys.append(y)
    return torch.cat(outs).numpy(), torch.cat(ys).numpy()
