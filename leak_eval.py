"""Leakage-stratified evaluation of CCT checkpoint across distance buckets.
Computes perceptual hashes (pHash), caches them, generates splits_clean/,
and evaluates accuracy and macro-F1 per distance bucket.
"""
import argparse
import json
import os
import shutil
from pathlib import Path
from PIL import Image
import imagehash
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import MRIDataset
from model import build_model
from train import pick_device


def load_or_compute_phash(splits_dir: str, cache_file: str):
    splits_path = Path(splits_dir)
    cache_path = Path(cache_file)

    if cache_path.exists():
        print(f"Loading cached pHashes from {cache_path}...")
        cache_df = pd.read_csv(cache_path)
        # Verify all splits are covered
        cached_paths = set(cache_df["path"])
        train_df = pd.read_csv(splits_path / "train.csv")
        val_df = pd.read_csv(splits_path / "val.csv")
        test_df = pd.read_csv(splits_path / "test.csv")
        all_paths = set(train_df["path"]) | set(val_df["path"]) | set(test_df["path"])
        if all_paths.issubset(cached_paths):
            print(f"All {len(all_paths)} images found in cache.")
            return cache_df

    print(f"Computing pHashes for images in {splits_dir}...")
    records = []
    for split_name in ("train", "val", "test"):
        df = pd.read_csv(splits_path / f"{split_name}.csv")
        print(f"Hashing {len(df)} images from {split_name}.csv...")
        for _, row in tqdm(df.iterrows(), total=len(df), desc=split_name):
            p = row["path"]
            with Image.open(p) as img:
                h = imagehash.phash(img)
            records.append({
                "path": p,
                "label_name": row["label_name"],
                "label": int(row["label"]),
                "split": split_name,
                "phash": str(h)
            })

    cache_df = pd.DataFrame(records)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_df.to_csv(cache_path, index=False)
    print(f"Saved pHash cache to {cache_path} ({len(cache_df)} entries).")
    return cache_df


def compute_min_hamming_distances(query_hashes, ref_hashes):
    # query_hashes: (Q, 64) bool, ref_hashes: (R, 64) bool
    min_dists = []
    chunk_size = 200
    for i in range(0, len(query_hashes), chunk_size):
        chunk = query_hashes[i:i + chunk_size]
        diff = chunk[:, None, :] ^ ref_hashes[None, :, :]
        dist = diff.sum(axis=2)  # (chunk_size, R)
        min_d = dist.min(axis=1)  # (chunk_size,)
        min_dists.extend(min_d.tolist())
    return np.array(min_dists, dtype=int)


def assign_bucket(dists):
    buckets = []
    for d in dists:
        if d == 0:
            buckets.append("0")
        elif 1 <= d <= 2:
            buckets.append("1-2")
        elif 3 <= d <= 5:
            buckets.append("3-5")
        else:
            buckets.append("6+")
    return np.array(buckets)


def main():
    parser = argparse.ArgumentParser(description="Leakage-stratified evaluation.")
    parser.add_argument("--splits", default="splits", help="Input splits directory")
    parser.add_argument("--splits_clean", default="splits_clean", help="Output clean splits directory")
    parser.add_argument("--run", default="runs/exp1", help="Path to original run directory")
    parser.add_argument("--cleaneval_run", default="runs/exp1_cleaneval", help="Path to clean eval run directory")
    args = parser.parse_args()

    cache_file = os.path.join(args.splits, "phash_cache.csv")
    phash_df = load_or_compute_phash(args.splits, cache_file)

    # Build path to hash mapping
    path_to_hash = dict(zip(phash_df["path"], phash_df["phash"]))

    # Read original split CSVs
    train_df = pd.read_csv(f"{args.splits}/train.csv")
    val_df = pd.read_csv(f"{args.splits}/val.csv")
    test_df = pd.read_csv(f"{args.splits}/test.csv")

    def to_bool_matrix(paths):
        hexes = [path_to_hash[p] for p in paths]
        return np.array([imagehash.hex_to_hash(h).hash.flatten() for h in hexes], dtype=bool)

    train_mat = to_bool_matrix(train_df["path"])
    val_mat = to_bool_matrix(val_df["path"])
    test_mat = to_bool_matrix(test_df["path"])

    print("Computing minimum Hamming distance to train set...")
    val_min_dist = compute_min_hamming_distances(val_mat, train_mat)
    test_min_dist = compute_min_hamming_distances(test_mat, train_mat)

    val_df["min_dist"] = val_min_dist
    val_df["bucket"] = assign_bucket(val_min_dist)

    test_df["min_dist"] = test_min_dist
    test_df["bucket"] = assign_bucket(test_min_dist)

    # Create splits_clean/ directory
    os.makedirs(args.splits_clean, exist_ok=True)
    # Copy train.csv and classes.csv unchanged
    train_df[["path", "label_name", "label"]].to_csv(f"{args.splits_clean}/train.csv", index=False)
    shutil.copy(f"{args.splits}/classes.csv", f"{args.splits_clean}/classes.csv")

    # Filter val and test with min_dist >= 3
    val_clean = val_df[val_df["min_dist"] >= 3][["path", "label_name", "label"]]
    test_clean = test_df[test_df["min_dist"] >= 3][["path", "label_name", "label"]]

    val_clean.to_csv(f"{args.splits_clean}/val.csv", index=False)
    test_clean.to_csv(f"{args.splits_clean}/test.csv", index=False)

    print("\n" + "=" * 60)
    print("DISTANCE BUCKET DISTRIBUTION (Hamming Distance to Train)")
    print("=" * 60)
    bucket_order = ["0", "1-2", "3-5", "6+"]
    val_bucket_counts = val_df["bucket"].value_counts().to_dict()
    test_bucket_counts = test_df["bucket"].value_counts().to_dict()

    print(f"{'Bucket':<10} | {'Val Images':<12} | {'Test Images':<12}")
    print("-" * 42)
    for b in bucket_order:
        print(f"{b:<10} | {val_bucket_counts.get(b, 0):<12} | {test_bucket_counts.get(b, 0):<12}")
    print("-" * 42)
    print(f"{'Total':<10} | {len(val_df):<12} | {len(test_df):<12}")
    print(f"{'Clean (>=3)':<10} | {len(val_clean):<12} | {len(test_clean):<12}")

    print("\n" + "=" * 60)
    print("PER-CLASS COUNTS IN splits_clean")
    print("=" * 60)
    print("Val Clean:", val_clean["label_name"].value_counts().to_dict())
    test_clean_counts = test_clean["label_name"].value_counts().to_dict()
    print("Test Clean:", test_clean_counts)

    # Check if any class in test_clean has fewer than 30 images
    under_30 = [c for c, count in test_clean_counts.items() if count < 30]
    if under_30:
        print(f"\n[ALERT] Test clean classes with fewer than 30 images: {under_30}")
    else:
        print("\nAll classes in clean test set have at least 30 images.")

    # Prepare cleaneval run directory
    os.makedirs(args.cleaneval_run, exist_ok=True)
    shutil.copy(f"{args.run}/best.pt", f"{args.cleaneval_run}/best.pt")
    if os.path.exists(f"{args.run}/config.json"):
        shutil.copy(f"{args.run}/config.json", f"{args.cleaneval_run}/config.json")
    print(f"\nCopied checkpoint and config to {args.cleaneval_run}")

    # Evaluate checkpoint on each bucket of test images
    print("\n" + "=" * 60)
    print(f"EVALUATING CHECKPOINT ({args.run}/best.pt) BY DISTANCE BUCKET")
    print("=" * 60)

    ck = torch.load(f"{args.run}/best.pt", map_location="cpu")
    cfg = ck["args"]
    classes = [line.strip() for line in open(f"{args.splits}/classes.csv") if line.strip()]
    dev = pick_device()
    print("Inference device:", dev)

    model = build_model(
        cfg["preset"], cfg["img_size"], len(classes),
        cfg["dropout"], 0.1, cfg["stoch_depth"]
    )
    model.load_state_dict(ck["model"])
    model.to(dev).eval()

    ds = MRIDataset(f"{args.splits}/test.csv", cfg["img_size"], train=False, clahe=not cfg["no_clahe"])
    dl = DataLoader(ds, 64, shuffle=False, num_workers=2)
    ys, ps = [], []
    with torch.no_grad():
        for x, y in dl:
            ps += model(x.to(dev)).argmax(1).cpu().tolist()
            ys += y.tolist()

    ys = np.array(ys)
    ps = np.array(ps)
    test_df["pred"] = ps
    test_df["true"] = ys

    # Compute metrics for each bucket
    bucket_results = {}
    print(f"{'Bucket':<10} | {'Test Count':<12} | {'Accuracy':<12} | {'Macro-F1':<12} | {'Note':<15}")
    print("-" * 65)

    for b in bucket_order:
        mask = (test_df["bucket"] == b).values
        cnt = int(mask.sum())
        if cnt > 0:
            b_ys = ys[mask]
            b_ps = ps[mask]
            acc = float(accuracy_score(b_ys, b_ps))
            f1 = float(f1_score(b_ys, b_ps, average="macro", zero_division=0))
        else:
            acc, f1 = 0.0, 0.0
        note = "N < 50 (noisy)" if cnt < 50 else ""
        bucket_results[b] = {
            "count": cnt,
            "accuracy": acc,
            "macro_f1": f1,
            "noisy": cnt < 50
        }
        print(f"{b:<10} | {cnt:<12} | {acc * 100:>10.2f}% | {f1:>12.4f} | {note:<15}")

    # Clean test (min_dist >= 3)
    clean_mask = (test_df["min_dist"] >= 3).values
    clean_cnt = int(clean_mask.sum())
    clean_acc = float(accuracy_score(ys[clean_mask], ps[clean_mask]))
    clean_f1 = float(f1_score(ys[clean_mask], ps[clean_mask], average="macro", zero_division=0))
    bucket_results["clean_test_ge_3"] = {
        "count": clean_cnt,
        "accuracy": clean_acc,
        "macro_f1": clean_f1,
        "noisy": False
    }

    # Full test
    full_cnt = len(ys)
    full_acc = float(accuracy_score(ys, ps))
    full_f1 = float(f1_score(ys, ps, average="macro", zero_division=0))
    bucket_results["full_test"] = {
        "count": full_cnt,
        "accuracy": full_acc,
        "macro_f1": full_f1,
        "noisy": False
    }

    print("-" * 65)
    print(f"{'Clean (>=3)':<10} | {clean_cnt:<12} | {clean_acc * 100:>10.2f}% | {clean_f1:>12.4f} |")
    print(f"{'Full (All)':<10} | {full_cnt:<12} | {full_acc * 100:>10.2f}% | {full_f1:>12.4f} |")

    # Save bucket metrics to json
    out_json = f"{args.cleaneval_run}/bucket_metrics.json"
    with open(out_json, "w") as f:
        json.dump(bucket_results, f, indent=2)
    print(f"\nSaved bucket metrics to {out_json}")


if __name__ == "__main__":
    main()
