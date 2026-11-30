"""Train CCT from scratch. Best checkpoint is chosen on VALIDATION macro-F1
(the test set is never touched here)."""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from data import MRIDataset
from model import build_model, n_params


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 1e-6 + (base - 1e-6) * 0.5 * (1 + math.cos(math.pi * p))


@torch.no_grad()
def evaluate(model, loader, dev, crit):
    model.eval()
    ys, ps, loss = [], [], 0.0
    for x, y in loader:
        x, y = x.to(dev), y.to(dev)
        out = model(x)
        loss += crit(out, y).item() * len(y)
        ys += y.tolist()
        ps += out.argmax(1).tolist()
    ys, ps = np.array(ys), np.array(ps)
    return loss / len(ys), float((ys == ps).mean()), float(f1_score(ys, ps, average="macro"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--out", default="runs/exp1")
    ap.add_argument("--preset", default="small", choices=["small", "medium", "large"])
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--stoch_depth", type=float, default=0.1)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=15, help="early stop on val F1")
    ap.add_argument("--no_clahe", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = pick_device()
    print("device:", dev)

    clahe = not a.no_clahe
    tr = MRIDataset(f"{a.splits}/train.csv", a.img_size, train=True, clahe=clahe)
    va = MRIDataset(f"{a.splits}/val.csv", a.img_size, train=False, clahe=clahe)
    tl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=(dev == "cuda"))
    vl = DataLoader(va, a.bs, shuffle=False, num_workers=a.workers)

    model = build_model(a.preset, a.img_size, 4, a.dropout, 0.1, a.stoch_depth).to(dev)
    print(f"params: {n_params(model):.2f}M")
    # no weight decay on biases / norm params
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    nodecay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": nodecay, "weight_decay": 0.0}], lr=a.lr)
    crit = nn.CrossEntropyLoss(label_smoothing=a.smoothing)
    val_crit = nn.CrossEntropyLoss()
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total = a.epochs * len(tl)
    warm = a.warmup_epochs * len(tl)
    step, best, bad = 0, -1.0, 0
    log = open(f"{a.out}/log.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_f1", "sec"])
    json.dump(vars(a), open(f"{a.out}/config.json", "w"), indent=2)

    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warm, a.lr)
            with torch.autocast(dev, enabled=use_amp):
                out = model(x)
                loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            tot += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        vloss, vacc, vf1 = evaluate(model, vl, dev, val_crit)
        w.writerow([ep, tot / n, correct / n, vloss, vacc, vf1, round(time.time() - t0, 1)])
        log.flush()
        print(f"ep {ep:3d} | train {tot/n:.3f}/{correct/n:.3f} | val {vloss:.3f}/{vacc:.3f} "
              f"f1 {vf1:.3f} | {time.time()-t0:.0f}s")
        if vf1 > best:
            best, bad = vf1, 0
            torch.save({"model": model.state_dict(), "args": vars(a), "val_f1": vf1, "epoch": ep},
                       f"{a.out}/best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop")
                break
    print(f"best val macro-F1: {best:.4f}")


if __name__ == "__main__":
    main()
