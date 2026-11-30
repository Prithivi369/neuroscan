"""Check for perceptual near-duplicate leakage between train and val/test splits."""
import argparse
from pathlib import Path
from PIL import Image
import imagehash
import numpy as np
import pandas as pd
from tqdm import tqdm


def hash_split(csv_path: str):
    df = pd.read_csv(csv_path)
    hashes = []
    hash_objs = []
    print(f"Hashing {len(df)} images from {csv_path}...")
    for p in tqdm(df["path"], desc=Path(csv_path).name):
        with Image.open(p) as img:
            h = imagehash.phash(img)
            hash_objs.append(h)
            # h.hash is a 8x8 boolean numpy array
            hashes.append(h.hash.flatten())
    df["hash_obj"] = hash_objs
    bool_matrix = np.array(hashes, dtype=bool)  # (N, 64)
    return df, bool_matrix


def count_near_duplicates(query_matrix, ref_matrix, threshold=2):
    # query: (Q, 64), ref: (R, 64)
    # Hamming distance between two boolean vectors of length 64 is count of unequal bits.
    # We can compute distance in chunks to be memory-efficient.
    near_dup_count = 0
    near_dup_indices = []
    min_distances = []

    # Chunk query to avoid large memory allocations
    chunk_size = 200
    for i in range(0, len(query_matrix), chunk_size):
        chunk = query_matrix[i:i + chunk_size]  # (C, 64)
        # chunk[:, None, :] != ref_matrix[None, :, :] has shape (C, R, 64)
        # Summing over axis 2 gives Hamming distance
        diff = chunk[:, None, :] ^ ref_matrix[None, :, :]
        dist = diff.sum(axis=2)  # (C, R)
        min_dist = dist.min(axis=1)  # (C,)
        min_distances.extend(min_dist.tolist())

        for idx_in_chunk, md in enumerate(min_dist):
            if md <= threshold:
                near_dup_count += 1
                near_dup_indices.append(i + idx_in_chunk)

    return near_dup_count, min_distances, near_dup_indices


def main():
    parser = argparse.ArgumentParser(description="Check for near-duplicate leakage across splits.")
    parser.add_argument("--splits_dir", default="splits", help="Directory containing train.csv, val.csv, test.csv")
    parser.add_argument("--threshold", type=int, default=2, help="Max hash distance to consider near-duplicate")
    args = parser.parse_args()

    train_df, train_mat = hash_split(f"{args.splits_dir}/train.csv")
    val_df, val_mat = hash_split(f"{args.splits_dir}/val.csv")
    test_df, test_mat = hash_split(f"{args.splits_dir}/test.csv")

    val_dups, val_dists, val_dup_idx = count_near_duplicates(val_mat, train_mat, threshold=args.threshold)
    test_dups, test_dists, test_dup_idx = count_near_duplicates(test_mat, train_mat, threshold=args.threshold)

    print("\n" + "=" * 50)
    print("LEAKAGE CHECK RESULTS (Perceptual Hash - pHash)")
    print(f"Threshold: Hamming distance <= {args.threshold}")
    print("=" * 50)
    print(f"Train images: {len(train_df)}")
    print(f"Val images:   {len(val_df)}")
    print(f"  -> Near-duplicates in train: {val_dups} / {len(val_df)} ({val_dups / len(val_df) * 100:.2f}%)")
    print(f"Test images:  {len(test_df)}")
    print(f"  -> Near-duplicates in train: {test_dups} / {len(test_df)} ({test_dups / len(test_df) * 100:.2f}%)")
    print("=" * 50)

    # Breakdown by exact match (distance = 0) vs near match (distance 1-2)
    val_dists = np.array(val_dists)
    test_dists = np.array(test_dists)
    print(f"Val distance breakdown:  dist==0: {(val_dists == 0).sum()}, dist in [1, 2]: {((val_dists > 0) & (val_dists <= args.threshold)).sum()}")
    print(f"Test distance breakdown: dist==0: {(test_dists == 0).sum()}, dist in [1, 2]: {((test_dists > 0) & (test_dists <= args.threshold)).sum()}")


if __name__ == "__main__":
    main()
