import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader

from data import MRIDataset
from model import build_model
from train import pick_device


def evaluate_checkpoint(ckpt_path: str, val_csv: str = "splits_clean/val.csv",
                        classes_csv: str = "splits_clean/classes.csv", out_json: str = None):
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = ck["args"]
    classes = [l.strip() for l in open(classes_csv) if l.strip()]
    dev = pick_device()

    model = build_model(
        preset=cfg["preset"],
        img_size=cfg["img_size"],
        num_classes=len(classes),
        dropout=cfg["dropout"],
        attention_dropout=0.1,
        stochastic_depth=cfg["stoch_depth"]
    )
    model.load_state_dict(ck["model"])
    model.to(dev).eval()

    clahe = not cfg.get("no_clahe", False)
    ds = MRIDataset(val_csv, cfg["img_size"], train=False, clahe=clahe)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=2)

    ys, ps = [], []
    with torch.no_grad():
        for x, y in dl:
            ps += model(x.to(dev)).argmax(1).cpu().tolist()
            ys += y.tolist()

    ys = np.array(ys)
    ps = np.array(ps)

    acc = float(accuracy_score(ys, ps))
    macro_f1 = float(f1_score(ys, ps, average="macro", zero_division=0))
    rep = classification_report(ys, ps, target_names=classes, digits=4, output_dict=True)
    cm = confusion_matrix(ys, ps)

    print(f"\nEvaluation on {val_csv} (N={len(ys)}):")
    print(f"Accuracy: {acc * 100:.2f}% | Macro-F1: {macro_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(ys, ps, target_names=classes, digits=4))
    print("Confusion Matrix (rows: true, cols: pred):")
    print(cm)

    results = {
        "checkpoint": ckpt_path,
        "val_csv": val_csv,
        "n_samples": len(ys),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "classification_report": rep,
        "confusion_matrix": cm.tolist(),
        "classes": classes
    }

    if out_json:
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved validation metrics to {out_json}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Path to best.pt")
    parser.add_argument("--val_csv", default="splits_clean/val.csv")
    parser.add_argument("--classes", default="splits_clean/classes.csv")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    evaluate_checkpoint(args.ckpt, args.val_csv, args.classes, args.out)


if __name__ == "__main__":
    main()
