import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch

from attention import attention_rollout
from data import eval_tf, preprocess
from model import build_model
from train import pick_device


def generate_rollouts(
    ckpt_path: str = "runs/final_frozen/best.pt",
    config_path: str = "runs/final_frozen/config.json",
    val_csv: str = "splits_clean/val.csv",
    classes_csv: str = "splits_clean/classes.csv",
    output_dir: str = "artifacts/attention_rollout_final"
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=False)

    df = pd.read_csv(val_csv)
    classes = [l.strip() for l in open(classes_csv) if l.strip()]

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ck["args"]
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

    # Deterministic selection: first correctly classified per class, plus first 4 misclassified
    correct_samples = {}
    misclassified_samples = []

    for idx, row in df.iterrows():
        p = row["path"]
        true_label = int(row["label"])
        true_class = row["label_name"]

        img = Image.open(p)
        proc = preprocess(img, size=cfg["img_size"], clahe=not cfg["no_clahe"])
        tensor = eval_tf()(proc).unsqueeze(0).to(dev)

        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)[0].cpu().numpy()
            pred_label = int(probs.argmax())
            pred_class = classes[pred_label]
            conf = float(probs[pred_label])

        if pred_label == true_label:
            if true_class not in correct_samples:
                correct_samples[true_class] = {
                    "csv_index": int(idx),
                    "path": p,
                    "true_class": true_class,
                    "pred_class": pred_class,
                    "model_score": conf,
                    "is_correct": True
                }
        else:
            if len(misclassified_samples) < 4:
                misclassified_samples.append({
                    "csv_index": int(idx),
                    "path": p,
                    "true_class": true_class,
                    "pred_class": pred_class,
                    "model_score": conf,
                    "is_correct": False
                })

    ordered_samples = []
    # 4 correct in sorted class order
    for c in classes:
        if c in correct_samples:
            ordered_samples.append(correct_samples[c])
    # up to 4 misclassified in CSV order
    ordered_samples.extend(misclassified_samples)

    manifest = []

    for i, item in enumerate(ordered_samples, start=1):
        status_label = "correct" if item["is_correct"] else "misclassified"
        fname = f"{i:02d}_{status_label}_{item['true_class']}.png"
        save_file = out_path / fname

        img = Image.open(item["path"])
        proc = preprocess(img, size=cfg["img_size"], clahe=not cfg["no_clahe"])
        tensor = eval_tf()(proc).unsqueeze(0).to(dev)

        heatmap = attention_rollout(model, tensor)
        gray = np.asarray(proc.convert("L"))

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), dpi=150)

        # Left: Preprocessed grayscale MRI
        axes[0].imshow(gray, cmap="gray")
        axes[0].set_title(f"Input MRI ({cfg['img_size']}x{cfg['img_size']})\nTrue: {item['true_class'].title()}", fontsize=10)
        axes[0].set_axis_off()

        # Right: Overlay
        axes[1].imshow(gray, cmap="gray")
        axes[1].imshow(heatmap, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
        pred_title_color = "darkgreen" if item["is_correct"] else "darkred"
        axes[1].set_title(
            f"Attention Rollout Overlay\nPred: {item['pred_class'].title()} ({item['model_score']*100:.1f}%)",
            fontsize=10,
            color=pred_title_color
        )
        axes[1].set_axis_off()

        # Bottom caption
        fig.suptitle(
            "Attention Rollout Visualization (Model attention flow; not a causal or clinical explanation)",
            fontsize=8,
            style="italic",
            y=0.04
        )
        fig.tight_layout(rect=[0, 0.05, 1, 0.98])
        fig.savefig(save_file, dpi=150)
        plt.close(fig)

        manifest_entry = {
            "file": fname,
            "filepath": str(save_file),
            "csv_index": item["csv_index"],
            "image_path": item["path"],
            "true_class": item["true_class"],
            "predicted_class": item["pred_class"],
            "model_score": item["model_score"],
            "is_correct": item["is_correct"],
            "description": "Attention rollout visualization showing attention flow across CCT encoder layers and sequence pool. Not a causal explanation, tumor localization, or clinical diagnostic tool."
        }
        manifest.append(manifest_entry)
        print(f"Saved figure {fname} (True: {item['true_class']}, Pred: {item['pred_class']}, Score: {item['model_score']*100:.1f}%)")

    manifest_file = out_path / "manifest.json"
    with open(manifest_file, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved manifest to {manifest_file} with {len(manifest)} examples.")


if __name__ == "__main__":
    generate_rollouts()