"""Build stratified train/val/test CSVs from a folder-per-class MRI dataset.

Expected layouts (auto-detected):
  A) <data_dir>/Training/<class>/*.jpg  and  <data_dir>/Testing/<class>/*.jpg
     (Kaggle "Brain Tumor MRI Dataset": glioma, meningioma, notumor, pituitary)
     -> Testing is kept as the test set; validation is carved out of Training.
  B) <data_dir>/<class>/*.jpg
     -> everything is split stratified 70/15/15.

Exact-duplicate images (same file bytes) are collapsed so the same picture can
never sit in both train and test (data leakage).
"""
import argparse
import hashlib
import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect(root: Path):
    rows = []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(cls_dir.rglob("*")):
            if f.suffix.lower() in EXTS:
                rows.append({"path": str(f.resolve()), "label_name": cls_dir.name})
    return pd.DataFrame(rows)


def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="splits")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    root = Path(a.data_dir)
    os.makedirs(a.out_dir, exist_ok=True)
    train_dir = next((root / n for n in ("Training", "training", "train") if (root / n).is_dir()), None)
    test_dir = next((root / n for n in ("Testing", "testing", "test") if (root / n).is_dir()), None)

    if train_dir and test_dir:
        trainval, test = collect(train_dir), collect(test_dir)
    else:
        alldf = collect(root)
        trainval, test = train_test_split(
            alldf, test_size=0.15, stratify=alldf.label_name, random_state=a.seed)

    # label mapping fixed by sorted class names so train/eval/app always agree
    classes = sorted(set(trainval.label_name) | set(test.label_name))
    cmap = {c: i for i, c in enumerate(classes)}

    for df in (trainval, test):
        df["md5"] = df.path.map(md5)
    before = len(trainval), len(test)
    trainval = trainval.drop_duplicates("md5")
    test = test.drop_duplicates("md5")
    test = test[~test.md5.isin(set(trainval.md5))]  # no train/test overlap
    print(f"dedup: trainval {before[0]}->{len(trainval)}, test {before[1]}->{len(test)}")

    train, val = train_test_split(
        trainval, test_size=a.val_frac, stratify=trainval.label_name, random_state=a.seed)

    for name, df in (("train", train), ("val", val), ("test", test)):
        df = df.assign(label=df.label_name.map(cmap)).drop(columns="md5")
        df.to_csv(f"{a.out_dir}/{name}.csv", index=False)
        print(f"{name}: {len(df)}  ", df.label_name.value_counts().to_dict())
    pd.Series(classes).to_csv(f"{a.out_dir}/classes.csv", index=False, header=False)
    print("classes:", cmap)


if __name__ == "__main__":
    main()
