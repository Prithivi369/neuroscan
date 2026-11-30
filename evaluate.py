import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from data import MRIDataset
from model import build_model
from train import pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/exp1")
    ap.add_argument("--splits", default="splits")
    a = ap.parse_args()

    ck = torch.load(f"{a.run}/best.pt", map_location="cpu")
    cfg = ck["args"]
    classes = [l.strip() for l in open(f"{a.splits}/classes.csv") if l.strip()]
    dev = pick_device()
    model = build_model(cfg["preset"], cfg["img_size"], len(classes), cfg["dropout"], 0.1,
                        cfg["stoch_depth"])
    model.load_state_dict(ck["model"])
    model.to(dev).eval()

    ds = MRIDataset(f"{a.splits}/test.csv", cfg["img_size"], train=False, clahe=not cfg["no_clahe"])
    dl = DataLoader(ds, 64, shuffle=False, num_workers=2)
    ys, ps = [], []
    with torch.no_grad():
        for x, y in dl:
            ps += model(x.to(dev)).argmax(1).cpu().tolist()
            ys += y.tolist()
    ys, ps = np.array(ys), np.array(ps)

    rep = classification_report(ys, ps, target_names=classes, digits=4, output_dict=True)
    print(classification_report(ys, ps, target_names=classes, digits=4))
    json.dump(rep, open(f"{a.run}/test_metrics.json", "w"), indent=2)

    cm = confusion_matrix(ys, ps)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(f"{a.run}/confusion_matrix.png", dpi=150)
    print("saved confusion_matrix.png and test_metrics.json in", a.run)


if __name__ == "__main__":
    main()
